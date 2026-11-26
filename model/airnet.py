from pathlib import Path
from dataclasses import dataclass
from numbers import Real
import time
from typing import Any, Dict, IO, Optional, Union

import torch
from torch import Tensor, nn

from .gaussian_head import ConfidenceGaussianHead
from .utils import pixel_to_xy, render


@dataclass(frozen=True)
class StageResult:
    image: Tensor             # [B, 3, H, W], unclamped RGB, live in soft training
    logits: Tensor            # [B, pH, pW], preselection
    confidence: Tensor        # [B, pH, pW], preselection
    new_count: Tensor         # [B], int64 render rows physically added
    cumulative_count: Tensor  # [B], int64 actual cumulative render rows
    unweighted_image: Tensor | None = None
    xys: tuple[Tensor, ...] = ()
    elapsed_seconds: float = 0.0


class AIRNet(nn.Module):
    def __init__(self, head_num: int, gaussian_head_config: dict,
                 quantize: bool = False, init_pretrained: bool = True,
                 router_config: Optional[dict] = None):
        super().__init__()
        if quantize:
            raise ValueError("confidence_v1 does not support quantization")
        if type(head_num) is not int or not 1 <= head_num <= 4:
            raise ValueError("expected 1–4 Gaussian heads")
        router_config = {} if router_config is None else router_config
        heads = [ConfidenceGaussianHead(gaussian_head_config, **router_config)
                 for _ in range(head_num)]
        self.gaussian_heads = nn.ModuleList(heads)
        self.head_num = head_num
        self.patch_size = heads[0].patch_size
        self.render_fn = render
        self.pixel_to_xy_fn = pixel_to_xy
        self.quantize = False
        self.feat_dim = heads[0].feat_dim
        if init_pretrained:
            self.init_weights()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path, IO[bytes]],
                        model_kwargs: Optional[Dict[str, Any]] = None, **hf_kwargs):
        checkpoint = torch.load(pretrained_model_name_or_path, map_location="cpu", weights_only=False)
        model_config = dict(checkpoint["model_config"])
        if model_kwargs is not None:
            model_config.update(model_kwargs)
        model_config["init_pretrained"] = False
        model = cls(**model_config)
        state = checkpoint.get("model")
        if state is None:
            state = {key.removeprefix("model."): value
                     for key, value in checkpoint["state_dict"].items()
                     if key.startswith("model.")}
        model.load_state_dict(state, strict=True)
        return model

    def init_weights(self):
        for head in self.gaussian_heads:
            head.init_weights()

    def enable_gradient_checkpointing(self):
        for head in self.gaussian_heads:
            head.enable_gradient_checkpointing()

    def enable_pytorch_native_sdpa(self):
        for head in self.gaussian_heads:
            head.enable_pytorch_native_sdpa()

    @torch.no_grad()
    def clone_next_head(self, stage: int) -> None:
        """Strict full-head clone, then reset only target confidence; no optimizer state."""
        if type(stage) is not int or not 1 <= stage < self.head_num:
            raise ValueError("stage must index a noninitial head")
        target = self.gaussian_heads[stage]
        target.load_state_dict(self.gaussian_heads[stage - 1].state_dict(), strict=True)
        target.router.reset_confidence()

    def forward(
        self, gt_image: Tensor, stage: int, *, 
        threshold: float | None = None,
        render_unweighted: bool | None = None,
    ) -> dict:
        """Render each prefix; only the confidence-weighted image feeds later heads.

        Soft calls default to a second, fully live render of the same predictions
        without multiplying RGB by confidence. Hard calls never render this auxiliary.
        """
        #############################
        # 1. 校验输入与渲染模式，硬裁剪仅用于推理
        #############################
        image = gt_image
        if type(stage) is not int or not 0 <= stage < self.head_num:
            raise ValueError("stage must be a zero-based active head index")
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3 or min(image.shape[-2:]) < 2:
            raise ValueError("expected nonempty [B, 3, H, W], H/W >= 2")
        if render_unweighted is not None and type(render_unweighted) is not bool:
            raise ValueError("render_unweighted must be None or bool")
        if render_unweighted is None:
            render_unweighted = threshold is None
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
                raise ValueError("threshold must be None or a real value in [0, 1]")
            if render_unweighted:
                raise ValueError("unweighted rendering requires threshold=None")
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("physical pruning requires eval/no_grad")

        #############################
        # 2. 初始化 patch 网格、黑色背景和逐级累计状态
        #############################
        b, _, h, w = image.shape
        ph, pw = [(n + self.patch_size - 1) // self.patch_size for n in (h, w)]
        grid = (b, ph, pw)
        last_image = torch.zeros_like(image, dtype=torch.float32)
        previous = None
        previous_unweighted = None
        results = []
        for s in range(stage + 1):
            #############################
            # 3. 用当前残差预测并解码高斯，confidence 只加权 RGB
            #############################
            started = time.perf_counter()
            pred = self.gaussian_heads[s](image - last_image)  # intentionally no detach
            if (pred.logits.shape != grid or pred.offset_xy.shape != grid + (2,)
                    or pred.centers.shape != grid + (2,) or pred.attributes.shape != grid + (6,)):
                raise ValueError("head candidate grid must match ceil(H/patch) by ceil(W/patch)")
            logits = pred.logits.float()
            c = logits.sigmoid()
            raw = pred.attributes.float()
            xy = self.pixel_to_xy_fn(self.patch_size * pred.offset_xy.float() + pred.centers.float(), h, w)
            scale = self.patch_size * raw[..., :2].sigmoid() + 0.5
            rotation = (2 * torch.pi) * raw[..., 2:3].sigmoid()
            unweighted_rgb = raw[..., 3:6].tanh()
            rgb = c.unsqueeze(-1) * unweighted_rgb
            #############################
            # 4. 保留全部新点或按阈值裁剪，再与历史高斯合并
            #############################
            packed = torch.cat((xy, scale, rotation, rgb), dim=-1).reshape(b, ph * pw, 8)
            if threshold is None:
                new = tuple(packed.unbind(0))
            else:
                keep = c.reshape(b, ph * pw) >= threshold
                new = tuple(rows[mask] for rows, mask in zip(packed.unbind(0), keep.unbind(0)))
            cumulative = new if previous is None else tuple(torch.cat((p, n)) for p, n in zip(previous, new))
            #############################
            # 5. 逐图渲染累计高斯，空集合直接输出黑图
            #############################
            rendered = []
            for rows in cumulative:
                if rows.shape[0] == 0:
                    rendered.append(last_image.new_zeros((3, h, w)))  # black, no fake fallback points
                else:
                    # Slices of the packed rows are strided; preserve native contiguous input.
                    xx, ss, rr, cc = (x.contiguous() for x in rows.split((2, 2, 1, 3), dim=-1))
                    rendered.append(self.render_fn(xx, ss, rr, cc, h, w)["image"])
            last_image = torch.stack(rendered)
            #############################
            # 6. 复用同一组高斯，不乘 confidence 渲染辅助 RGB 分支
            #############################
            unweighted_image = None
            if render_unweighted:
                # Reuse these exact predictions/geometry in the same candidate order.
                # There is no confidence multiplication or detach in this branch;
                # earlier confidence can still affect it through later live residuals.
                packed_unweighted = torch.cat((xy, scale, rotation, unweighted_rgb), dim=-1).reshape(b, ph * pw, 8)
                new_unweighted = tuple(packed_unweighted.unbind(0))
                cumulative_unweighted = (new_unweighted if previous_unweighted is None else
                                         tuple(torch.cat((p, n)) for p, n in zip(previous_unweighted, new_unweighted)))
                rendered_unweighted = []
                for rows in cumulative_unweighted:
                    xx, ss, rr, cc = (x.contiguous() for x in rows.split((2, 2, 1, 3), dim=-1))
                    rendered_unweighted.append(self.render_fn(xx, ss, rr, cc, h, w)["image"])
                unweighted_image = torch.stack(rendered_unweighted)
                previous_unweighted = cumulative_unweighted
            #############################
            # 7. 记录本级结果与点数，更新下一层所需的累计高斯
            #############################
            counts = image.new_tensor([(n.shape[0], a.shape[0]) for n, a in zip(new, cumulative)], dtype=torch.int64)
            results.append(StageResult(last_image, logits, c, counts[:, 0], counts[:, 1],
                                       unweighted_image=unweighted_image,
                                       xys=tuple(rows[:, :2] for rows in cumulative),
                                       elapsed_seconds=time.perf_counter() - started))
            previous = cumulative
        #############################
        # 8. 汇总各级图像、高斯数量、坐标和耗时
        #############################
        stages = tuple(results)
        count = stages[-1].cumulative_count.float()
        candidates = stages[-1].confidence[0].numel() * len(stages)
        return {
            "confidence_stages": stages,
            "stage_results": [{"image": row.image, "unweighted_image": row.unweighted_image,
                               "confidence": row.confidence, "logits": row.logits,
                               "xys": row.xys} for row in stages],
            "gaussian_num": count,
            "gaussian_nums_per_stage": [row.cumulative_count.float().mean() for row in stages],
            "time_cost_per_stage": [row.elapsed_seconds for row in stages],
            "router_usage": count / candidates,
            "xys": stages[-1].xys,
            "quant_image": None,
            "quant_loss": None,
            "quant_unit_bit": None,
            "quant_total_bits": None,
            "quant_bpp": None,
        }