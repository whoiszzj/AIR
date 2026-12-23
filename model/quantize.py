"""Learnable uniform quantization of decoded, physically retained Gaussians."""
import constriction
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .utils import pixel_to_xy


DEFAULT_BITS = {"xy": (8, 8), "scaling": (7, 7), "rotation": (7,), "YCrCb": (8, 4, 4)}


def _varint_bits(value: int) -> int:
    return 8 * max(1, (int(value).bit_length() + 6) // 7)


def parameter_ans_bits(symbols: torch.Tensor) -> int:
    """Parameter ANS payload + estimated per-channel tables and group shape, not a container."""
    matrix = symbols.detach().to(device="cpu", dtype=torch.int32).numpy()
    if matrix.shape[0] == 0:
        return 0
    bits = sum(_varint_bits(n) for n in matrix.shape)
    for column in matrix.T:
        unique, inverse, counts = np.unique(column, return_inverse=True, return_counts=True)
        if len(unique) > 1:
            probabilities = counts.astype(np.float64) / len(column)
            model = constriction.stream.model.Categorical(probabilities, perfect=False)
            encoder = constriction.stream.stack.AnsCoder()
            encoder.encode_reverse(inverse.astype(np.int32), model)
            bits += encoder.get_compressed().nbytes * 8
        # A single symbol needs no ANS stream. Its symbol and count still cost bits.
        bits += len(unique) * (8 if unique[-1] <= 255 else 16)
        delta = np.diff(counts, prepend=0)
        bits += sum(_varint_bits(2 * int(n) if n >= 0 else -2 * int(n) - 1) for n in delta)
        bits += _varint_bits(len(column))
    return bits


def rgb_to_ycrcb(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb.unbind(-1)
    return torch.stack((0.299 * r + 0.587 * g + 0.114 * b,
                        0.5 * r - 0.418688 * g - 0.081312 * b,
                        -0.168736 * r - 0.331264 * g + 0.5 * b), dim=-1)


def ycrcb_to_rgb(ycrcb: torch.Tensor) -> torch.Tensor:
    y, cr, cb = ycrcb.unbind(-1)
    return torch.stack((y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb), dim=-1)


class UniformQuantizer(nn.Module):
    def __init__(self, bits, cls_dim):
        super().__init__()
        if not bits or any(type(b) is not int or not 1 <= b <= 16 for b in bits):
            raise ValueError("Expected integer bit widths in [1, 16]")
        self.num_channels = len(bits)
        self.eps = 1e-8
        widths = torch.tensor(bits, dtype=torch.int32)
        self.register_buffer("bits_per_channel", widths)
        self.register_buffer("qmin_per_channel", torch.zeros_like(widths, dtype=torch.float32))
        self.register_buffer("qmax_per_channel", (2 ** widths - 1).float())
        self.raw_scale = nn.Parameter(torch.zeros(self.num_channels))
        self.beta = nn.Parameter(torch.zeros(self.num_channels))
        self.offset_net = nn.Linear(cls_dim, self.num_channels * 2)
        nn.init.zeros_(self.offset_net.weight)
        nn.init.zeros_(self.offset_net.bias)

    @torch.no_grad()
    def initialize_range(self, lower, upper):
        """Use observed min/max without replacing optimizer Parameters."""
        lower = torch.as_tensor(lower, device=self.raw_scale.device, dtype=torch.float64)
        upper = torch.as_tensor(upper, device=self.raw_scale.device, dtype=torch.float64)
        if (lower.shape != (self.num_channels,) or upper.shape != lower.shape
                or not torch.isfinite(lower).all() or not torch.isfinite(upper).all() or (upper < lower).any()):
            raise ValueError("Expected finite ordered bounds for every quantization channel")
        step = ((upper - lower) / self.qmax_per_channel.double()).clamp_min(2 * self.eps)
        target = step - self.eps
        self.raw_scale.copy_(target + torch.log(-torch.expm1(-target)))
        self.beta.copy_(lower)

    def image_offsets(self, feature):
        if feature is None:  # Shared-only stage: bypass the offset network entirely.
            return self.beta.new_zeros((self.num_channels, 2))
        return 0.5 * self.offset_net(feature).reshape(self.num_channels, 2).tanh()

    def forward(self, x, feature, *, measure_bits=False, return_offsets=False, freeze_shared=False):
        offset = self.image_offsets(feature)
        raw_scale, beta = self.raw_scale, self.beta
        if freeze_shared:
            # DDP keeps one parameter registration throughout. A detached range has no
            # gradient or AdamW update (including weight decay), while offsets still do.
            raw_scale, beta = raw_scale.detach(), beta.detach()
        step = F.softplus(raw_scale + offset[:, 0]) + self.eps
        beta = beta + offset[:, 1]
        q_unclipped = (x - beta) / step
        q = torch.maximum(torch.minimum(q_unclipped, self.qmax_per_channel), self.qmin_per_channel)
        symbols = q.round()
        codes = q + (symbols - q).detach() if self.training else symbols
        x_hat = codes * step + beta
        outside = (q_unclipped.detach() < self.qmin_per_channel) | (q_unclipped.detach() > self.qmax_per_channel)
        result = (x_hat, 0.01 * F.l1_loss(x_hat, x),
                  parameter_ans_bits(symbols) if measure_bits else 0, outside.float().mean(0))
        return (*result, offset) if return_offsets else result


class FeedForwardGaussianCodec(nn.Module):
    """No patch-size assumption: inputs are decoded offsets (pixels), scales, rotation and raw RGB."""
    def __init__(self, cls_dim, head_num, bit_widths=None):
        super().__init__()
        bits = DEFAULT_BITS if bit_widths is None else bit_widths
        if (set(bits) != set(DEFAULT_BITS)
                or any(len(bits[name]) != len(default) for name, default in DEFAULT_BITS.items())):
            raise ValueError("Expected eight bit widths grouped as xy, scaling, rotation and YCrCb")
        self.head_num, self.cls_dim = head_num, cls_dim
        self.xy_quantizer = UniformQuantizer(bits["xy"], cls_dim)
        self.scaling_quantizer = UniformQuantizer(bits["scaling"], cls_dim)
        self.rotation_quantizer = UniformQuantizer(bits["rotation"], cls_dim)
        self.color_quantizer = UniformQuantizer(bits["YCrCb"], cls_dim)
        self.cls_fusion = nn.Linear(head_num * cls_dim, cls_dim)
        with torch.no_grad():
            eye = torch.eye(cls_dim, device=self.cls_fusion.weight.device, dtype=self.cls_fusion.weight.dtype)
            self.cls_fusion.weight.copy_(eye.repeat(1, head_num) / head_num)
            self.cls_fusion.bias.zero_()

    def range_quantizers(self):
        return self.xy_quantizer, self.scaling_quantizer, self.rotation_quantizer, self.color_quantizer

    @torch.no_grad()
    def initialize_ranges(self, lower, upper):
        lower, upper = torch.as_tensor(lower), torch.as_tensor(upper)
        if lower.shape != (8,) or upper.shape != (8,):
            raise ValueError("Calibration requires all eight decoded quantization channels")
        for quantizer, lo, hi in zip(self.range_quantizers(), lower.split((2, 2, 1, 3)), upper.split((2, 2, 1, 3))):
            quantizer.initialize_range(lo, hi)

    def quantization_feature(self, cls_tokens):
        if len(cls_tokens) != self.head_num or any(token is None for token in cls_tokens):
            raise ValueError("Quantization requires one CLS token from every mature head")
        first = cls_tokens[0]
        if (first.ndim != 2 or first.shape[1] != self.cls_dim
                or any(token.shape != first.shape or token.device != first.device for token in cls_tokens)):
            raise ValueError("All CLS tokens must share the expected batch, width and device")
        return self.cls_fusion(torch.cat(cls_tokens, dim=-1).to(self.cls_fusion.weight.dtype))

    def image_offsets(self, feature):
        """Return [8, 2] bounded raw-scale and beta corrections for one image."""
        return torch.cat([q.image_offsets(feature) for q in self.range_quantizers()], dim=0)

    def quantize_parameters(self, rows, feature, anchors, height, width, *, measure_bits=False, return_offsets=False,
                            freeze_shared=False):
        offsets, scales, rotation, rgb = rows.split((2, 2, 1, 3), dim=-1)
        channels = (offsets, scales, rotation, rgb_to_ycrcb(rgb))
        results = [q(x, feature, measure_bits=measure_bits, return_offsets=return_offsets, freeze_shared=freeze_shared)
                   for q, x in zip(self.range_quantizers(), channels)]
        xy, scale, angle, color = (row[0] for row in results)
        stats = (sum(row[1] for row in results), sum(row[2] for row in results), torch.cat([row[3] for row in results]))
        if return_offsets:
            stats = (*stats, torch.cat([row[4] for row in results], dim=0))
        # Keep the renderer in the positive scale domain even if a learned offset shifts a range below it.
        return (pixel_to_xy(xy + anchors, height, width), scale.clamp_min(0.5), angle, ycrcb_to_rgb(color)), stats
