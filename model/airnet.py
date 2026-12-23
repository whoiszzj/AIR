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

    @property
    def candidate_count(self) -> int:
        return self.confidence[0].numel()  # per image, before pruning this head


class AIRNet(nn.Module):
    def __init__(self, head_num: int, gaussian_head_config: dict,
                 quantize: bool = False, init_pretrained: bool = True,
                 router_config: Optional[dict] = None,
                 quantization_bits: dict | None = None):
        super().__init__()
        if quantization_bits is not None and not quantize:
            raise ValueError("Codec bit widths require quantize=True")
        if type(head_num) is not int or not 1 <= head_num <= 4:
            raise ValueError("expected 1–4 Gaussian heads")
        router_config = {} if router_config is None else router_config
        heads = [ConfidenceGaussianHead(gaussian_head_config, **router_config) for _ in range(head_num)]
        self.gaussian_heads = nn.ModuleList(heads)
        self.head_num = head_num
        self.patch_size = heads[0].patch_size
        self.render_fn = render
        self.pixel_to_xy_fn = pixel_to_xy
        self.feat_dim = heads[0].feat_dim
        if init_pretrained:
            self.init_weights()
        self.quantize = quantize
        if quantize:
            if self.head_num != 4:
                raise ValueError("Quantization requires all four mature Gaussian heads")
            from .quantize import FeedForwardGaussianCodec
            self.gaussian_codec = FeedForwardGaussianCodec(
                heads[0].encoder.dim_features, self.head_num, quantization_bits,
            )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path, IO[bytes]],
                        model_kwargs: Optional[Dict[str, Any]] = None, **hf_kwargs):
        checkpoint = torch.load(pretrained_model_name_or_path, map_location="cpu", weights_only=False)
        model_config = dict(checkpoint["model_config"])
        if model_kwargs is not None:
            model_config.update(model_kwargs)
        if model_config.pop("head_input_mode", "residual") != "residual":
            raise ValueError("Checkpoint does not use the active residual architecture")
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
        source, target = self.gaussian_heads[stage - 1], self.gaussian_heads[stage]
        if source.patch_size != target.patch_size:
            raise ValueError("Progressive cloning requires matching head patch sizes")
        target.load_state_dict(source.state_dict(), strict=True)
        target.router.reset_confidence()

    def forward(self, gt_image: Tensor, stage: int, *, threshold: float | None = None,
                render_unweighted: bool | None = None) -> dict:
        """Confidence-weighted prefixes, optionally pruned for legacy inference."""
        return self._forward_path(gt_image, stage, threshold=threshold,
                                  render_unweighted=render_unweighted)

    def forward_hard(self, gt_image: Tensor, stage: int, threshold: float, *,
                     collect_quant_parameters: bool = False, quantize_output: bool | None = None,
                     measure_parameter_bits: bool = False, quantization_mode: str = "joint") -> dict:
        """Quantization adds a final render; floating Hard prefixes keep their own live residuals."""
        apply_quantization = self.quantize if quantize_output is None else quantize_output
        if measure_parameter_bits and not apply_quantization:
            raise ValueError("An explicit codec output is required for parameter-rate measurement")
        output = self._forward_path(gt_image, stage, threshold=threshold, hard_raw=True,
                                    collect_quant_parameters=collect_quant_parameters, quantize_output=apply_quantization)
        return self._finish_quantization(output, gt_image, quantization_mode, measure_parameter_bits)

    def forward_soft_hard(self, gt_image: Tensor, stage: int, threshold: float, *,
                          quantization_mode: str = "joint") -> dict:
        """Share H1 predictions; later heads follow their own live residuals."""
        if stage != self.head_num - 1:
            raise ValueError("soft/hard finetuning requires all mature heads")
        # Keep all parameters registered with DDP. Only the codec range enters
        # the graph in epoch one; the floating predictions and buffers stay fixed.
        with torch.set_grad_enabled(torch.is_grad_enabled() and quantization_mode != "shared_only"):
            soft = self._forward_path(gt_image, stage, capture_first=True)
            hard = self._forward_path(gt_image, stage, threshold=threshold, hard_raw=True,
                                      shared_first=soft.pop("_first_prediction"), quantize_output=self.quantize)
        self._finish_quantization(hard, gt_image, quantization_mode, False)
        return {"soft": soft, "hard": hard, "threshold": threshold}

    def _finish_quantization(self, output, image, mode, measure_bits):
        codec_inputs = output.pop("_codec_inputs", None)
        if mode not in ("joint", "shared_only", "offset_only") or (mode != "joint" and codec_inputs is None):
            raise ValueError("Quantization mode requires the mature Hard/raw codec")
        if codec_inputs is not None:
            if mode == "joint":
                quantized = self._quantized_output(*codec_inputs, image, measure_parameter_bits=measure_bits)
            else:
                quantized = self._quantized_output(*codec_inputs, image, measure_parameter_bits=measure_bits, mode=mode)
            output.update(quantized)
        return output

    def _quantized_output(self, params, anchors, cls_tokens, image, *, measure_parameter_bits, mode="joint"):
        _, _, h, w = image.shape
        codec = self.gaussian_codec
        feature = None if mode == "shared_only" else codec.quantization_feature(cls_tokens)
        images, losses, bits, clipping, offsets = [], [], [], [], []
        for i, (rows, centers) in enumerate(zip(params, anchors)):
            per_image = None if feature is None else feature[i:i + 1]
            if not rows.shape[0]:
                images.append(image.new_zeros((3, h, w)))
                # All-empty batches still have a valid zero diagnostic gradient.
                correction = codec.image_offsets(per_image)
                if per_image is None:
                    loss = sum(q.raw_scale.sum() + q.beta.sum() for q in codec.range_quantizers()) * 0
                else:
                    loss = correction.sum() * 0 if mode == "offset_only" else per_image.sum() * 0
                losses.append(loss)
                bits.append(0)
                clipping.append(image.new_zeros(8))
                offsets.append(correction)
                continue
            args, (loss, size, clip, offset) = codec.quantize_parameters(
                rows, per_image, centers, h, w, measure_bits=measure_parameter_bits,
                return_offsets=True, freeze_shared=mode == "offset_only",
            )
            images.append(self.render_fn(*(x.contiguous() for x in args), h, w)["image"])
            losses.append(loss)
            bits.append(size)
            clipping.append(clip)
            offsets.append(offset)
        return {"quant_image": torch.stack(images), "quant_loss": torch.stack(losses),
                "quant_offsets": torch.stack(offsets), "quant_clip_fraction": torch.stack(clipping),
                "quant_bpp": image.new_tensor(bits, dtype=torch.float32) / (h * w) if measure_parameter_bits else None}

    def _forward_path(self, gt_image: Tensor, stage: int, *, threshold: float | None = None,
                      render_unweighted: bool | None = None, hard_raw: bool = False,
                      capture_first: bool = False, shared_first=None, collect_quant_parameters: bool = False,
                      quantize_output: bool = False) -> dict:
        """Render each floating prefix on the current path's live residual."""
        #############################
        # 1. 校验输入与渲染模式
        #############################
        image = gt_image
        if type(stage) is not int or not 0 <= stage < self.head_num:
            raise ValueError("stage must be a zero-based active head index")
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3 or min(image.shape[-2:]) < 2:
            raise ValueError("expected nonempty [B, 3, H, W], H/W >= 2")
        if render_unweighted is not None and type(render_unweighted) is not bool:
            raise ValueError("render_unweighted must be None or bool")
        if hard_raw and threshold is None:
            raise ValueError("hard/raw requires a confidence threshold")
        collect = collect_quant_parameters or quantize_output
        if collect and (not hard_raw or stage != self.head_num - 1 or self.head_num != 4):
            raise ValueError("Quantization and calibration require the mature Hard/raw path")
        if quantize_output and not self.quantize:
            raise ValueError("This model has no quantization codec")
        if render_unweighted is None:
            render_unweighted = threshold is None
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
                raise ValueError("threshold must be None or a real value in [0, 1]")
            if render_unweighted:
                raise ValueError("unweighted rendering requires threshold=None")
            if not hard_raw and (self.training or torch.is_grad_enabled()):
                raise RuntimeError("Pruned confidence-weighted RGB requires eval/no_grad")

        #############################
        # 2. 初始化 patch 网格、黑色背景和逐级累计状态
        #############################
        b, _, h, w = image.shape
        last_image = torch.zeros_like(image, dtype=torch.float32)
        previous = None
        previous_unweighted = None
        kept_parameters, kept_anchors, cls_tokens = [], [], []
        results = []
        for s in range(stage + 1):
            #############################
            # 3. 用当前残差预测并解码高斯，confidence 只加权 RGB
            #############################
            started = time.perf_counter()
            head = self.gaussian_heads[s]
            p = head.patch_size
            ph, pw = (h + p - 1) // p, (w + p - 1) // p
            grid = (b, ph, pw)
            pred = shared_first if s == 0 and shared_first is not None else head(image - last_image)
            if s == 0 and capture_first:
                first_prediction = pred
            if (pred.logits.shape != grid or pred.offset_xy.shape != grid + (2,)
                    or pred.centers.shape != grid + (2,) or pred.attributes.shape != grid + (6,)):
                raise ValueError(f"Head {s + 1} grid must match ceil(H/{p}) by ceil(W/{p})")
            logits = pred.logits.float()
            c = logits.sigmoid()
            raw = pred.attributes.float()
            offsets, centers = p * pred.offset_xy.float(), pred.centers.float()
            xy = self.pixel_to_xy_fn(offsets + centers, h, w)
            scale = p * raw[..., :2].sigmoid() + 0.5
            rotation = (2 * torch.pi) * raw[..., 2:3].sigmoid()
            unweighted_rgb = raw[..., 3:6].tanh()
            rgb = unweighted_rgb if hard_raw else c.unsqueeze(-1) * unweighted_rgb
            #############################
            # 4. 保留全部新点或按阈值裁剪，再与历史高斯合并
            #############################
            packed = torch.cat((xy, scale, rotation, rgb), dim=-1).reshape(b, ph * pw, 8)
            if threshold is None:
                new = tuple(packed.unbind(0))
            else:
                keep = c.detach().reshape(b, ph * pw) >= threshold
                new = tuple(rows[mask] for rows, mask in zip(packed.unbind(0), keep.unbind(0)))
            cumulative = new if previous is None else tuple(torch.cat((p, n)) for p, n in zip(previous, new))
            if collect:
                # The exact same keep masks select pixel offsets, decoded parameters and anchors.
                decoded = torch.cat((offsets, scale, rotation, unweighted_rgb), dim=-1).reshape(b, ph * pw, 8)
                kept_parameters.append(tuple(rows[mask] for rows, mask in zip(decoded, keep)))
                if quantize_output:
                    kept_anchors.append(tuple(row[mask] for row, mask in zip(centers.reshape(b, ph * pw, 2), keep)))
                    cls_tokens.append(pred.cls_token)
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
        candidates = sum(row.candidate_count for row in stages)
        output = {
            "confidence_stages": stages,
            "stage_results": [{"image": row.image, "unweighted_image": row.unweighted_image,
                               "confidence": row.confidence, "logits": row.logits,
                               "xys": row.xys} for row in stages],
            "gaussian_num": count,
            "gaussian_nums_per_stage": [row.cumulative_count.float().mean() for row in stages],
            "time_cost_per_stage": [row.elapsed_seconds for row in stages],
            "router_usage": count / candidates,
            "xys": stages[-1].xys,
        }
        if collect:
            params = tuple(torch.cat(parts, dim=0) for parts in zip(*kept_parameters))
            if collect_quant_parameters:
                output["quant_parameters"] = params
            if quantize_output:
                anchors = tuple(torch.cat(parts, dim=0) for parts in zip(*kept_anchors))
                output["_codec_inputs"] = (params, anchors, cls_tokens)
        if capture_first:
            output["_first_prediction"] = first_prediction
        return output
