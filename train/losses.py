import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp, isfinite
from dataclasses import dataclass
from bisect import bisect_right


class SSIM(torch.nn.Module):
    def __init__(self, window_size = 11, size_average = True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(self.channel)

    def _gaussian(self):
        gauss = torch.Tensor([exp(-(x - self.window_size//2)**2/float(2*1.5**2)) for x in range(self.window_size)])
        return gauss/gauss.sum()

    def _create_window(self, channel):
        _1D_window = self._gaussian().unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = Variable(_2D_window.expand(channel, 1, self.window_size, self.window_size).contiguous())
        return window

    def _ssim(self, img1, img2):
        mu1 = F.conv2d(img1, self.window, padding = self.window_size//2, groups = self.channel)
        mu2 = F.conv2d(img2, self.window, padding = self.window_size//2, groups = self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1*img1, self.window, padding = self.window_size//2, groups = self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding = self.window_size//2, groups = self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding = self.window_size//2, groups = self.channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return ssim_map.mean()
        else:
            return ssim_map

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = self._create_window(channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel


        return self._ssim(img1, img2)

class RGBLoss(nn.Module):
    def __init__(self, lambda_val=0.7):
        super(RGBLoss, self).__init__()
        self.lambda_val = lambda_val
        self.ssim = SSIM(size_average=False)

    def forward(self, pred, target):
        mse_loss = F.mse_loss(pred, target, reduction='none')
        mse_loss = mse_loss.mean(dim=tuple(range(1, pred.dim())))

        ssim_loss = 1 - self.ssim(pred, target)
        ssim_loss = ssim_loss.mean(dim=tuple(range(1, pred.dim())))

        loss = self.lambda_val * mse_loss + (1 - self.lambda_val) * ssim_loss
        return loss # [B]


STAGE_STARTS = (0, 30_000, 50_000, 70_000)


def stage_for_update(completed_steps, stage_starts=STAGE_STARTS):
    return bisect_right(stage_starts, completed_steps) - 1


@dataclass(frozen=True)
class Ramp:
    delay: int
    full: int

    def __post_init__(self):
        if type(self.delay) is not int or type(self.full) is not int or not 0 <= self.delay < self.full:
            raise ValueError("ramp requires integer 0 <= delay < full")

    def __call__(self, age):
        return min(1.0, max(0.0, (age - self.delay) / (self.full - self.delay)))


@dataclass(frozen=True)
class ConfidenceRegularization:
    count: float = 0.005
    color_aux: float = 0.25
    count_ramp: Ramp = Ramp(2_000, 8_000)
    color_aux_ramp: Ramp = Ramp(0, 2_000)

    def __post_init__(self):
        if isinstance(self.count, bool) or not isfinite(self.count) or self.count < 0:
            raise ValueError("count coefficient must be finite and nonnegative")
        if isinstance(self.color_aux, bool) or not isfinite(self.color_aux) or self.color_aux <= 0:
            raise ValueError("color_aux coefficient must be finite and positive")


@dataclass(frozen=True)
class ConfidenceLoss:
    total: torch.Tensor
    rgb: tuple
    count: tuple
    weights: tuple
    color_aux: tuple
    ssim: tuple


def _reconstruction(pred, target, ssim_fn):
    pred = pred.float().contiguous()
    similarity = ssim_fn(pred, target, reduction="mean")
    return 0.7 * F.l1_loss(pred, target) + 0.3 * (1 - similarity), similarity.detach()


def confidence_loss(stages, target, *, ssim_fn, completed_steps,
                    regularization=ConfidenceRegularization(), stage_starts=STAGE_STARTS, mature_heads=False):
    if type(completed_steps) is not int or completed_steps < 0:
        raise ValueError("completed_steps must be a nonnegative integer")
    if (not stages or len(stages) > len(stage_starts)
            or (not mature_heads and completed_steps < stage_starts[len(stages) - 1])):
        raise ValueError("loss prefixes must be active at completed_steps")
    gt = target.float().contiguous()
    rgb, count, weights, aux, ssim = [], [], [], [], []
    for index, stage in enumerate(stages):
        if stage.unweighted_image is None:
            raise ValueError("all active soft stages require unweighted RGB")
        term, similarity = _reconstruction(stage.image, gt, ssim_fn)
        rgb.append(term)
        ssim.append(similarity)
        raw_loss, _ = _reconstruction(stage.unweighted_image, gt, ssim_fn)
        count.append(stage.confidence.float().mean())
        age = completed_steps - stage_starts[index]
        count_ramp = 1.0 if mature_heads else regularization.count_ramp(age)
        aux_ramp = 1.0 if mature_heads else regularization.color_aux_ramp(age)
        weights.append(regularization.count * count_ramp)
        aux.append(regularization.color_aux * aux_ramp * raw_loss)
    total = sum(rgb)
    for weight, term in zip(weights, count):
        total = total + weight * term
    total = total + sum(aux)
    return ConfidenceLoss(total, tuple(rgb), tuple(count), tuple(weights), tuple(aux), tuple(ssim))


def sample_hard_threshold(completed_steps: int, seed: int = 114514,
                          lower: float = 0.0, upper: float = 0.5) -> float:
    """Draw the same uniform threshold on each rank for this update."""
    from random import Random
    if (type(completed_steps) is not int or completed_steps < 0 or type(seed) is not int
            or not 0 <= lower < upper <= 1):
        raise ValueError("invalid hard threshold clock, seed or interval")
    return Random(seed + completed_steps * 1_000_003).uniform(lower, upper)


@dataclass(frozen=True)
class TrainingObjective:
    total: torch.Tensor
    soft: ConfidenceLoss
    hard_rgb: tuple
    hard_ssim: tuple
    quant_rgb: torch.Tensor | None = None
    quant_ssim: torch.Tensor | None = None
    quant_parameters: torch.Tensor | None = None


def training_objective(paths, target, *, ssim_fn, completed_steps, regularization,
                       stage_starts, hard_weight=1.0, quantization_loss=None, shared_only=False):
    if shared_only and quantization_loss is None:
        raise ValueError("Shared-only training requires the quantization objective")
    # QAT starts its own clock with pretrained heads and fully active regularization.
    soft = confidence_loss(paths["soft"]["confidence_stages"], target, ssim_fn=ssim_fn,
                           completed_steps=completed_steps, regularization=regularization,
                           stage_starts=stage_starts, mature_heads=quantization_loss is not None)
    if "hard" not in paths:
        if quantization_loss is not None:
            raise ValueError("Quantization requires the physically pruned Hard/raw branch")
        return TrainingObjective(soft.total, soft, (), ())
    hard = paths["hard"]["confidence_stages"]
    if (len(hard) != len(soft.rgb) or isinstance(hard_weight, bool)
            or not isfinite(hard_weight) or hard_weight <= 0):
        raise ValueError("Hard prefixes must match soft prefixes and have a positive reconstruction weight")
    gt = target.float().contiguous()
    terms, ssim = [], []
    for row in hard:
        if row.unweighted_image is not None:
            raise ValueError("Hard/raw has no separate color auxiliary loss")
        term, similarity = _reconstruction(row.image, gt, ssim_fn)
        terms.append(term)
        ssim.append(similarity)
    total = soft.total + hard_weight * sum(terms)
    result = (total, soft, tuple(terms), tuple(ssim))
    hard_output = paths["hard"]
    if quantization_loss is None:
        if "quant_image" in hard_output:
            raise ValueError("Codec output requires an explicit quantization objective")
        return TrainingObjective(*result)
    if "quant_image" not in hard_output or "quant_image" in paths["soft"]:
        raise ValueError("Quantized reconstruction must come only from the final Hard/raw union")
    quant_rgb, quant_ssim = _reconstruction(hard_output["quant_image"], gt, ssim_fn)
    quant_parameters = hard_output["quant_loss"].mean()
    quant_total = quantization_loss["rgb"] * quant_rgb + quantization_loss["parameters"] * quant_parameters
    total = quant_total if shared_only else total + quant_total
    return TrainingObjective(total, *result[1:], quant_rgb, quant_ssim, quant_parameters)
