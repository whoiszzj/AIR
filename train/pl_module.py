import os
import json
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2
import torch
import pytorch_lightning as pl
import torch.distributed as dist
from fused_ssim import fused_ssim

from model.airnet import AIRNet
from train.utils import build_optimizer, build_lr_scheduler, compute_psnr
from train.losses import ConfidenceRegularization, Ramp, stage_for_update, STAGE_STARTS, training_objective, sample_hard_threshold
from train.checkpoint import VERSION, training_identity, gather_rng, restore_rng
from train.dataloader import reset_train_iterator


def _three_sig(value: float) -> str:
    return f"{value:#.3g}".rstrip(".")


class AIRNetLightningModule(pl.LightningModule):
    """LightningModule wrapping AIRNet for training with logging and custom checkpoints."""

    def __init__(
        self,
        config: Dict[str, Any],
        workspace: str,
        enable_gradient_checkpointing: bool = True,
        log_every: int = 20,
        vis_every: int = 200,
        num_vis_images: int = 32,
        seed: Optional[int] = None,
        num_iterations: int = 10000,
        batch_size_forward: int = 5,
        initialize_from_config: bool = True
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["config"])  # keep CLI params in ckpt
        self.config = config
        self.workspace = workspace
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        self.log_every = int(log_every)
        self.vis_every = int(vis_every)
        self.num_vis_images = int(num_vis_images)
        self.seed_value = seed
        self.batch_size_forward = int(batch_size_forward)
        
        self.max_stage = self.config["model"]["head_num"] - 1
        self.training_config = self.config.get("training", {})
        self.fixed_heads = self.training_config.get("stage_policy", "progressive") == "all"
        self.soft_hard = self.training_config.get("mode", "soft") == "soft_hard"
        self.cur_stage = self.max_stage if self.fixed_heads else 0
        if self.soft_hard and not self.fixed_heads:
            raise ValueError("soft/hard requires all mature heads")
        self.stage_starts = tuple(self.config.get("stage_starts", STAGE_STARTS))[:self.max_stage + 1]
        if (len(self.stage_starts) != self.max_stage + 1 or self.stage_starts[0] != 0
                or any(type(step) is not int for step in self.stage_starts)
                or any(a >= b for a, b in zip(self.stage_starts, self.stage_starts[1:]))):
            raise ValueError("stage_starts must be increasing optimizer-update counts from zero")
        cfg = self.config.get("confidence_loss", {})
        self.regularization = ConfidenceRegularization(
            count=cfg.get("count", 0.005), color_aux=cfg.get("color_aux", 0.25),
            count_ramp=Ramp(*cfg.get("count_ramp", (2000, 8000))),
            color_aux_ramp=Ramp(*cfg.get("color_aux_ramp", (0, 2000))))
        self._identity = None
        self._resume_rng = None
        self._resume_step = None
        self._resume_data_epoch = None
        self._resume_observation = None
        # model
        model_options = dict(self.config["model"])
        if not initialize_from_config or self.config.get("initialization", {}).get("mode", "none") != "none":
            model_options["init_pretrained"] = False
        self.model = AIRNet(**model_options)
        self.quantized_hard = self.model.quantize
        if self.quantized_hard and (not self.soft_hard or "quantization" not in self.config):
            raise ValueError("The codec requires the mature Soft+Hard training objective")
        self._quantization_calibration_proof = None
        self._shared_only_steps = self.config.get("quantization", {}).get("shared_only_steps")
        self._shared_lock_sha256 = None
        self._staged_parameters = None
        
        self.head_num = self.config["model"]["head_num"]
        assert self.head_num == self.max_stage + 1, f"head_num must be equal to max_stage + 1, but got {self.head_num} != {self.max_stage + 1}"
        
        if self.enable_gradient_checkpointing:
            self.model.enable_gradient_checkpointing()

        # convert to sync batch norm
        self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

        self.total_num_steps: int = int(num_iterations) if num_iterations is not None else 0

        self._initialization_proof = None
        self._last_validated_step = None
        self._train_eta_anchor: Optional[Tuple[int, float]] = None
        # visualization cache
        self._vis_batches: Optional[List[Dict[str, Any]]] = None



    def _record(self, name, payload, all_ranks=False):
        import time
        if not all_ranks and not self.trainer.is_global_zero:
            return
        job = os.environ.get("SLURM_JOB_ID", "local")
        if all_ranks:
            path = Path(self.workspace) / "attempts" / f"job_{job}" / f"{name}_rank_{self.global_rank}.jsonl"
        else:
            path = Path(self.workspace) / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps({"time": time.time(), "job_id": job,
                                     "rank": int(self.global_rank), **payload}, allow_nan=False) + "\n")

    def _expected_stage(self, step):
        return self.max_stage if self.fixed_heads else sum(step > b for b in self.stage_starts[1:])

    def update_stage(self):
        if self.fixed_heads:
            if self.cur_stage != self.max_stage:
                raise RuntimeError("Mature-head training must not clone or reset pretrained heads")
            return
        target = stage_for_update(int(self.global_step), self.stage_starts)
        if target == self.cur_stage:
            return
        if target != self.cur_stage + 1 or int(self.global_step) != self.stage_starts[target]:
            raise RuntimeError("Invalid progressive head activation clock")
        optimizer = self.trainer.optimizers[0]
        if any(parameter in optimizer.state for parameter in self.model.gaussian_heads[target].parameters()):
            raise RuntimeError("Dormant head already has optimizer moments")
        self.model.clone_next_head(target)
        self.cur_stage = target

    def _quantization_mode(self, completed_steps):
        if self._shared_only_steps is None:
            return "joint"
        return "shared_only" if completed_steps < self._shared_only_steps else "offset_only"

    def on_train_batch_start(self, batch, batch_idx):
        self.update_stage()
        if self._shared_only_steps is not None:
            train_heads = self._quantization_mode(int(self.global_step)) == "offset_only"
            if self.model.gaussian_heads.training != train_heads:
                self.model.gaussian_heads.train(train_heads)

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer):
        # AdamW must skip inactive parameters, not consume a materialized zero grad.
        optimizer.zero_grad(set_to_none=True)

    def on_before_optimizer_step(self, optimizer):
        if self._staged_parameters is not None:
            shared, other = self._staged_parameters
            shared_only = self._quantization_mode(int(self.global_step)) == "shared_only"
            frozen = other if shared_only else shared
            if any(p.grad is not None for p in frozen) or (shared_only and any(p.grad is None for p in shared)):
                raise RuntimeError("Quantization stage has gradients on frozen parameters or lost its shared gradients")

    def data_epoch(self):
        if self._resume_data_epoch is not None and int(self.global_step) == self._resume_step:
            return self._resume_data_epoch
        return int(self.current_epoch)

                
    def on_train_start(self) -> None:
        """Check the initialization or own resume before the first training update."""
        if self.trainer.is_global_zero and self.vis_every > 0:
            try:
                self.prepare_vis_batches(self.config["valid_data"], 1)
                self.visualize_epoch_step(epoch=0, epoch_step=0, batch_size_forward=1)
            except Exception as error:
                raise RuntimeError("Initial visualization failed") from error
        self._identity = self._checkpoint_identity()
        if self._resume_rng is not None:
            restore_rng(self._resume_rng)
            optimizer = self.trainer.optimizers[0]
            observation = (len(optimizer.state), [group["lr"] for group in optimizer.param_groups])
            if (observation != self._resume_observation or int(self.global_step) != self._resume_step
                    or int(self.current_epoch) != self._resume_data_epoch):
                raise RuntimeError("Trainer did not restore the complete optimizer, LR, loops and data epoch")
        initialization = self.config.get("initialization", {})
        if initialization.get("mode", "none") != "none" and self._initialization_proof is None:
            raise RuntimeError("External initialization requires its complete verified parent proof")
        if self._resume_step is None:
            if int(self.global_step) != 0 or int(self.current_epoch) != 0 or self.trainer.optimizers[0].state:
                raise RuntimeError("Fresh training must start with empty optimizer state and zero clock")
        expected_world = self.training_config.get("num_nodes", 1) * self.training_config.get("devices", 1)
        if int(self.trainer.world_size) != expected_world:
            raise RuntimeError("Actual training topology differs from the effective configuration")
        quantization = {}
        if self.quantized_hard:
            from train.quantization.calibration import calibrate_quantization
            scheduler = self.trainer.lr_scheduler_configs[0].scheduler
            optimizer = self.trainer.optimizers[0]
            if (not isinstance(optimizer, torch.optim.AdamW) or not isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
                    or scheduler.last_epoch != int(self.current_epoch)
                    or scheduler.base_lrs != [group["lr"] for group in self.config["optimizer"]["params"]]
                    or scheduler.get_last_lr() != [group["lr"] for group in optimizer.param_groups]):
                raise RuntimeError("Quantization must use the new run's AdamW and local StepLR clock")
            calibrate_quantization(self)
            quantization = {"calibration_sha256": self._quantization_calibration_proof["sha256"]}
            if self._shared_only_steps is not None:
                from train.quantization.checkpoint import shared_parameter_names
                named = dict(self.model.named_parameters())
                shared = set(shared_parameter_names(named))
                self._staged_parameters = (tuple(named[k] for k in named if k in shared),
                                           tuple(named[k] for k in named if k not in shared))
                quantization["quantization_mode"] = self._quantization_mode(int(self.global_step))
        self._record("startup", {"event": "formal_train_start", "global_step": int(self.global_step),
                     "epoch": int(self.current_epoch), "patch_size": self.model.patch_size,
                     "active_stage": self.cur_stage, "optimizer_entries": len(self.trainer.optimizers[0].state),
                     "lrs": [g["lr"] for g in self.trainer.optimizers[0].param_groups],
                     "scheduler_last_epoch": self.trainer.lr_scheduler_configs[0].scheduler.last_epoch,
                     "initialization": self._initialization_proof, "native": self._identity["native"],
                     **quantization}, all_ranks=True)
        if self.trainer.is_global_zero:
            self._train_eta_anchor = None
            print(f"[Train] patch_size={self.model.patch_size} Hn=loss/PSNR(dB)/SSIM/use(%)", flush=True)

    def configure_optimizers(self):
        """One optimizer and an epoch-based scheduler for both phase layouts."""
        optimizer = build_optimizer(self.model, self.config["optimizer"])  # type: ignore[index]
        lr_scheduler = build_lr_scheduler(optimizer, self.config["lr_scheduler"])  # type: ignore[index]
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }



    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """One lifecycle for every objective: input → forward → loss → logging."""
        image = batch["image"].to(self.device)
        clock = self.training_config.get("loss_step_offset", 0) + int(self.global_step)
        paths = self._forward_training_paths(image, clock)
        objective = training_objective(
            paths, image, ssim_fn=fused_ssim, completed_steps=clock,
            regularization=self.regularization, stage_starts=self.stage_starts,
            hard_weight=self.training_config.get("hard_weight", 1.0),
            quantization_loss=self.config["quantization"]["loss"] if self.quantized_hard else None,
            shared_only=self._quantization_mode(int(self.global_step)) == "shared_only",
        )
        self._log_training_step(image, paths, objective, clock, batch_idx)
        return objective.total

    def _selection(self, clock, *, evaluation=False):
        config = self.training_config.get("selection", {})
        if evaluation:
            return config.get("eval_threshold", 0.5)
        return sample_hard_threshold(clock, self.seed_value, **config.get("sample", {}))

    def _forward_training_paths(self, image, clock):
        if self.soft_hard:
            return self.model.forward_soft_hard(image, self.cur_stage, self._selection(clock),
                                                quantization_mode=self._quantization_mode(int(self.global_step)))
        return {"soft": self.model(image, self.cur_stage)}

    def _training_eta(self, completed_steps: int, end_step: int) -> str:
        """Estimate wall time from sampled steps in this attempt, not from the parent clock."""
        now = perf_counter()
        if self._train_eta_anchor is None:
            self._train_eta_anchor = (completed_steps, now)
            return "--"
        first_step, first_time = self._train_eta_anchor
        observed_steps = completed_steps - first_step
        if observed_steps <= 0:
            return "--"
        seconds = ceil((now - first_time) / observed_steps * max(0, end_step - completed_steps))
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @torch.no_grad()
    def _log_training_step(self, image, paths, objective, clock, batch_idx):
        """All batches feed epoch means; sampled step logs have one field contract.

        Epoch-only Lightning reductions happen at epoch end. Step metrics share
        one packed reduction at first/every-log_every update, never one NCCL
        collective per field per training batch. JSON is explicitly pre-backward.
        """
        soft = paths["soft"]
        metrics = {"loss/total": objective.total, "loss/rgb": sum(objective.soft.rgb),
                   "loss/aux": sum(objective.soft.color_aux),
                   "loss/count": sum(w * value for w, value in zip(objective.soft.weights, objective.soft.count)),
                   "train/G-Res": soft["gaussian_num"].mean() / (image.shape[2] * image.shape[3]),
                   "train/RUsage": soft["router_usage"].mean(),
                   "train/soft_points": soft["gaussian_num"].mean()}
        branches = [("soft", "", objective.soft.rgb, objective.soft.ssim, 1.0)]
        if "hard" in paths:
            hard = paths["hard"]
            weight = self.training_config.get("hard_weight", 1.0)
            branches.append(("hard", "hard_", objective.hard_rgb, objective.hard_ssim, weight))
            metrics.update({"loss/hard_rgb": weight * sum(objective.hard_rgb),
                            "train/hard_points": hard["gaussian_num"].mean(),
                            "train/hard_RUsage": hard["router_usage"].mean()})
            metrics["train/tau"] = image.new_tensor(paths["threshold"])
            if self.quantized_hard:
                metrics.update({"loss/quant_rgb": objective.quant_rgb, "loss/quant_parameters": objective.quant_parameters,
                                "train/quant_psnr": compute_psnr(hard["quant_image"], image).mean(),
                                "train/quant_ssim": objective.quant_ssim,
                                "train/quant_clip_fraction": hard["quant_clip_fraction"].mean()})
                scale, beta = hard["quant_offsets"].abs().mean(dim=(0, 1)).unbind()
                metrics.update({"train/quant_offset_abs_raw_scale": scale, "train/quant_offset_abs_beta": beta})
        head_keys = {}
        for label, prefix, rgb_losses, similarities, weight in branches:
            head_keys[label] = []
            for i, (row, rgb, ssim) in enumerate(zip(paths[label]["confidence_stages"], rgb_losses, similarities)):
                keys = (f"loss/{prefix}rgb_{i}", f"train/{prefix}psnr_{i}",
                        f"train/{prefix}ssim_{i}", f"train/{prefix}usage_{i}")
                usage = row.new_count.float().mean() / row.candidate_count
                metrics.update(zip(keys, (rgb if label == "soft" else weight * rgb,
                                          compute_psnr(row.image, image).mean(), ssim, usage)))
                metrics[f"train/{prefix}conf_mean_{i}"] = row.confidence.mean()
                head_keys[label].append(keys)
        for name, value in metrics.items():
            self.log(name + "_epoch", value, on_step=False, on_epoch=True, sync_dist=True,
                     batch_size=int(image.shape[0]), prog_bar=False)
        step = int(self.global_step) + 1
        accum = self.training_config.get("accumulate_grad_batches", 1)
        should_log = step == (self._resume_step or 0) + 1 or step % self.log_every == 0
        if not should_log or (batch_idx + 1) % accum:
            return
        packed = torch.stack([value.detach().double() for value in metrics.values()])
        if dist.is_initialized():
            dist.all_reduce(packed)
            packed /= dist.get_world_size()
        for name, value in zip(metrics, packed):
            self.log(name + "_step", value, on_step=True, on_epoch=False,
                     sync_dist=False, batch_size=int(image.shape[0]), prog_bar=False)
        if not self.trainer.is_global_zero:
            return
        values = dict(zip(metrics, packed.cpu().tolist()))
        epoch = int(self.current_epoch)
        stage = {"quantization_mode": self._quantization_mode(step - 1)} if self._shared_only_steps else {}
        self._record("training_metrics", {"logging_schema_version": 2, "global_step": step,
                     "source_step": clock + 1, "epoch": epoch, "logged_before_backward": True, **stage, **values})
        end_step = self.training_config["end_step"]
        eta = self._training_eta(step - 1, end_step)  # This update has not reached backward yet.
        header = f"[Train] epoch={epoch + 1} step={step}/{end_step} eta={eta}"
        for label, groups in head_keys.items():
            if label == "soft":
                detail = "total=" + _three_sig(values["loss/total"])
            else:
                detail = "tau=" + _three_sig(values["train/tau"])
            heads = []
            for i, (loss, psnr, ssim, usage) in enumerate(groups, 1):
                fields = [_three_sig(values[key]) for key in (loss, psnr, ssim)]
                fields.append(_three_sig(100 * values[usage]) + "%")
                heads.append(f"H{i}=" + "/".join(fields))
            print(f"{header} {label} {detail} " + " ".join(heads), flush=True)
        if self.quantized_hard:
            q = "/".join(_three_sig(values[key]) for key in
                         ("loss/quant_rgb", "loss/quant_parameters", "train/quant_psnr", "train/quant_ssim"))
            detail = f"clip={_three_sig(100 * values['train/quant_clip_fraction'])}%"
            scale = _three_sig(values["train/quant_offset_abs_raw_scale"])
            beta = _three_sig(values["train/quant_offset_abs_beta"])
            detail += f" offset_abs(raw_scale/beta)={scale}/{beta}"
            mode = self._quantization_mode(step - 1)
            print(f"{header} quant[{mode}] RGB-loss/param-loss/PSNR/SSIM={q} {detail}", flush=True)

    def on_train_epoch_start(self):
        if self._shared_only_steps is not None:
            from train.quantization.checkpoint import shared_range_sha256
            step = int(self.global_step)
            mode = self._quantization_mode(step)
            if mode == "offset_only" and (self._shared_lock_sha256 is None or
                    shared_range_sha256(self.model.state_dict()) != self._shared_lock_sha256):
                raise RuntimeError("Offset epoch does not retain the locked epoch-one shared range")
            self._record("startup", {"event": "quantization_stage", "global_step": step,
                         "epoch": int(self.current_epoch), "quantization_mode": mode,
                         "shared_lock_sha256": self._shared_lock_sha256}, all_ranks=True)
        if self._resume_rng is not None:
            self.trainer.train_dataloader.generator.set_state(self._resume_rng["train_generator"].cpu())
            self._validation_loader().generator.set_state(self._resume_rng["val_generator"].cpu())
            self._resume_rng = None
        reset_train_iterator(self.trainer)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"],
                 on_step=False, on_epoch=True, sync_dist=True, prog_bar=False)

    
    
    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        """Epoch-based stage sync; run epoch-local-step visualization on rank-0."""
        if self.trainer is None:
            return
             
        # Rank-0 only: epoch-local visualization (e.g., every 1000 steps within current epoch)
        if self.trainer.is_global_zero:
            try:
                epoch_step = int(batch_idx) + 1
                if self.vis_every > 0 and (epoch_step % self.vis_every == 0 or epoch_step == 1):
                    self.visualize_epoch_step(epoch=int(self.current_epoch), epoch_step=epoch_step, batch_size_forward=1)
            except Exception:
                raise Exception("Visualization failed")


    # -------- Validation --------
    def on_validation_epoch_start(self):
        self._validation_labels = (("soft", "hard") if self.soft_hard else
                                   ("soft", "hard_0.1", "hard_0.2", "hard_0.3", "hard_0.4", "hard_0.5",
                                    "color_only_same_gaussians"))
        paths = len(self._validation_labels)
        self._val_sum = torch.zeros((paths, self.cur_stage + 1, 3), device=self.device, dtype=torch.float64)
        self._val_count = torch.zeros(paths, device=self.device, dtype=torch.int64)
        if self.quantized_hard:
            # Validation at the first boundary still measures shared-only.
            self._val_quantization_mode = self._quantization_mode(int(self.current_epoch) * self.total_num_steps)
            self._val_quant = torch.zeros(6, device=self.device, dtype=torch.float64)

    def _accumulate_validation(self, image, path_index, outputs, *, color_only=False):
        self._val_count[path_index] += image.shape[0]
        for i, row in enumerate(outputs["confidence_stages"]):
            render = row.unweighted_image if color_only else row.image
            self._val_sum[path_index, i, 0] += compute_psnr(render, image).double().sum()
            self._val_sum[path_index, i, 1] += row.cumulative_count.double().sum()
            self._val_sum[path_index, i, 2] += row.confidence.flatten(1).double().mean(1).sum()

    def validation_step(self, batch, batch_idx):
        image = batch["image"].to(self.device)
        soft = self.model(image, self.cur_stage, render_unweighted=not self.soft_hard)
        self._accumulate_validation(image, 0, soft)
        if self.soft_hard:
            hard = self.model.forward_hard(image, self.cur_stage, self._selection(0, evaluation=True),
                                           measure_parameter_bits=self.quantized_hard,
                                           quantization_mode=self._val_quantization_mode if self.quantized_hard else "joint")
            self._accumulate_validation(image, 1, hard)
            if self.quantized_hard:
                self._val_quant[0] += compute_psnr(hard["quant_image"], image).double().sum()
                self._val_quant[1] += hard["gaussian_num"].double().sum()
                self._val_quant[2] += hard["quant_bpp"].double().sum()
                self._val_quant[3] += hard["quant_clip_fraction"].double().mean(1).sum()
                self._val_quant[4:] += hard["quant_offsets"].abs().double().mean(dim=1).sum(dim=0)
        else:
            # Preserve the master Soft-only validation views, not an adaptation sweep.
            self._accumulate_validation(image, 6, soft, color_only=True)
            for i, tau in enumerate((0.1, 0.2, 0.3, 0.4, 0.5), 1):
                self._accumulate_validation(image, i, self.model(image, self.cur_stage, threshold=tau))

    def on_validation_epoch_end(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self._val_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._val_count, op=dist.ReduceOp.SUM)
            if self.quantized_hard:
                dist.all_reduce(self._val_quant, op=dist.ReduceOp.SUM)
        expected = int(self.config["valid_data"]["max_valid_num"])
        if not self.trainer.sanity_checking and not torch.all(self._val_count == expected):
            raise RuntimeError("Validation must visit every frozen image once on each path")
        means = self._val_sum / self._val_count.clamp_min(1).view(-1, 1, 1)
        for path_index, label in enumerate(self._validation_labels):
            for index in range(self.cur_stage + 1):
                for field, value in zip(("psnr", "points", "confidence"), means[path_index, index]):
                    self.log(f"val/{label}/{field}_{index}", value, on_step=False, on_epoch=True,
                             sync_dist=True, reduce_fx="mean", prog_bar=False)
                if path_index == 0:
                    self.log(f"val/psnr_{index}", means[0, index, 0], on_step=False, on_epoch=True,
                             sync_dist=True, reduce_fx="mean", prog_bar=False)
        quant_values = None
        quant_keys = ("psnr", "points", "parameter_bpp", "clip_fraction", "offset_abs_raw_scale", "offset_abs_beta")
        if self.quantized_hard:
            quant_values = self._val_quant / self._val_count[1].clamp(min=1)
            for key, value in zip(quant_keys, quant_values):
                self.log("val/quantized/" + key, value, on_step=False, on_epoch=True, sync_dist=False)
        if not self.trainer.sanity_checking:
            self._last_validated_step = int(self.global_step)
            if self.trainer.is_global_zero:
                paths = {label: dict(zip(("psnr", "points", "confidence"), means[i].T.cpu().tolist()))
                         for i, label in enumerate(self._validation_labels)}
                epoch = int(self.current_epoch)
                if quant_values is not None:
                    paths["quantized"] = dict(zip(quant_keys, quant_values.cpu().tolist()),
                                              bitrate_scope="parameter ANS payload + estimated tables only",
                                               mode=self._val_quantization_mode)
                self._record("validation_metrics", {"global_step": self._last_validated_step, "epoch": epoch,
                             "count": expected, "patch_size": self.model.patch_size,
                             "paths": paths})
                header = f"[Val] epoch={epoch + 1} step={self._last_validated_step}"
                for label in (("soft", "hard") if self.soft_hard else ("soft",)):
                    values = paths[label]
                    heads = [f"H{i}={_three_sig(psnr)}/{_three_sig(points)}"
                             for i, (psnr, points) in enumerate(zip(values["psnr"], values["points"]), 1)]
                    print(f"{header} {label} PSNR/points " + " ".join(heads), flush=True)
                if quant_values is not None:
                    values = paths["quantized"]
                    scores = "/".join(_three_sig(values[key]) for key in quant_keys[:3])
                    detail = f"clip={_three_sig(100 * values['clip_fraction'])}%"
                    scale = _three_sig(values["offset_abs_raw_scale"])
                    beta = _three_sig(values["offset_abs_beta"])
                    detail += f" offset_abs(raw_scale/beta)={scale}/{beta}"
                    print(f"{header} quant[{self._val_quantization_mode}] PSNR/points/parameter-bpp={scores} {detail}", flush=True)

    # -------- Visualization helpers --------
    def prepare_vis_batches(self, data_config: Dict[str, Any], batch_size_forward: int) -> None:
        """Collect a fixed set of batches for visualization and save GT images once."""
        if self._vis_batches is not None:
            return
        self._vis_batches = []
        num_vis_images = self.num_vis_images // batch_size_forward * batch_size_forward
        
        from train.dataloader import build_valid_dataloader as _build_valid
        loader = _build_valid(data_config, batch_size_forward)
        # Use DataLoader to gather a fixed number of batches deterministically
        for i, batch in enumerate(loader):
            if i >= num_vis_images // batch_size_forward:
                break
            # Ensure tensors are on CPU for later save; keep raw tensors for model
            self._vis_batches.append(batch)

        # save GT once
        save_dir = Path(self.workspace).joinpath("vis/gt")
        save_dir.mkdir(parents=True, exist_ok=True)
        idx_global = 0
        for i_batch, batch in enumerate(self._vis_batches):
            image = batch["image"].cpu().numpy()
            info: List[Dict[str, Any]] = batch["info"]
            for i_instance in range(image.shape[0]):
                save_sub = save_dir.joinpath(f"{idx_global:04d}")
                save_sub.mkdir(parents=True, exist_ok=True)
                image_i = (image[i_instance].transpose(1, 2, 0) * 255).astype(np.uint8)
                cv2.imwrite(str(save_sub.joinpath("image.jpg")), cv2.cvtColor(image_i, cv2.COLOR_RGB2BGR))
                with save_sub.joinpath("info.json").open("w") as f:
                    json.dump(info[i_instance], f)
                idx_global += 1


    def visualize_epoch_step(self, epoch: int, epoch_step: int, batch_size_forward: int) -> None:
        """Run fixed-setup visualization and save renders/points for (epoch, epoch_step) on rank 0."""
        if self._vis_batches is None:
            return
        save_dir = Path(self.workspace).joinpath(f"vis/epoch_{epoch:04d}", f"step_{epoch_step:06d}")
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.eval()
        with torch.inference_mode():
            for i_batch, batch in enumerate(self._vis_batches):
                image = batch["image"].to(self.device)
                out = self.model(image, stage=self.cur_stage)

                # New output structure: use stage_results list
                stage_results: List[Dict[str, torch.Tensor]] = out.get("stage_results", [])
                imgs: List[torch.Tensor] = [sr["image"].clamp(0, 1) for sr in stage_results]
                num_stages = len(stage_results)

                # Per-image metrics for each stage (no batch mean; keep [B])
                psnr_per_stage: List[torch.Tensor] = [compute_psnr(imgs[s], image) for s in range(num_stages)]

                # Scalar tensors for global stats
                gaussians_num = out["gaussian_num"].detach().cpu().numpy()
                router_usage = out["router_usage"].detach().cpu().numpy()

                # xys may be list[Tensor] or None; only used to visualize last-stage points
                xys_list = out.get("xys", None)

                # Convert tensors to numpy for saving
                image_np = image.clamp(0, 1).detach().cpu().numpy()                # [B,3,H,W]
                imgs_np: List[np.ndarray] = [img.detach().cpu().numpy() for img in imgs]
                # Error maps per stage: [B,1,H,W] -> numpy
                error_maps_np: List[np.ndarray] = [
                    (imgs[s] - image).pow(2).mean(dim=1, keepdim=True).detach().cpu().numpy()
                    for s in range(num_stages)
                ]
                # Patch-level MSE/SSIM error maps from model outputs (if available)
                mse_error_maps_np: List[Optional[np.ndarray]] = []
                ssim_error_maps_np: List[Optional[np.ndarray]] = []
                for s in range(num_stages):
                    mse_err = stage_results[s].get("mse_error", None)
                    ssim_err = stage_results[s].get("ssim_error", None)
                    if mse_err is None:
                        mse_error_maps_np.append(None)
                    else:
                        mse_error_maps_np.append(mse_err.detach().cpu().numpy())
                    if ssim_err is None:
                        ssim_error_maps_np.append(None)
                    else:
                        ssim_error_maps_np.append(ssim_err.detach().cpu().numpy())

                for i in range(image.shape[0]):
                    idx = i_batch * batch_size_forward + i
                    sub = save_dir.joinpath(f"{idx:04d}")
                    os.makedirs(sub, exist_ok=True)

                    # Assemble info with dynamic stages
                    info_dict: Dict[str, Any] = {
                        "gaussians_num": float(gaussians_num[i]),
                        "G_res": float(gaussians_num[i]) / float(image_np.shape[2] * image_np.shape[3]),
                        "router_usage": float(router_usage[i]),
                        "num_stages": int(num_stages),
                    }
                    for s in range(num_stages):
                        info_dict[f"psnr_{s}"] = float(psnr_per_stage[s][i])
                    # Save info.json
                    with open(sub.joinpath("info.json"), "w") as f:
                        json.dump(info_dict, f, indent=4)

                    # Save GT and per-stage renders
                    image_np_i = (image_np[i].transpose(1, 2, 0) * 255).astype(np.uint8)
                    cv2.imwrite(str(sub.joinpath("image.jpg")), cv2.cvtColor(image_np_i, cv2.COLOR_RGB2BGR))
                    for s in range(num_stages):
                        render_np_i = (imgs_np[s][i].transpose(1, 2, 0) * 255).astype(np.uint8)
                        cv2.imwrite(str(sub.joinpath(f"render_stage_{s+1}.jpg")), cv2.cvtColor(render_np_i, cv2.COLOR_RGB2BGR))
                        # Save error heatmap for this stage
                        err_i = error_maps_np[s][i][0]
                        err_norm = (err_i - err_i.min()) / (err_i.max() - err_i.min() + 1e-8)
                        err_uint8 = (err_norm * 255).astype(np.uint8)
                        err_color = cv2.applyColorMap(err_uint8, cv2.COLORMAP_JET)
                        cv2.imwrite(str(sub.joinpath(f"error_stage_{s+1}.png")), err_color)
                        # Save patch-level MSE error heatmap if available
                        if mse_error_maps_np[s] is not None:
                            mse_patch = mse_error_maps_np[s][i]  # [ph, pw]
                            H, W = image_np_i.shape[:2]
                            mse_resized = cv2.resize(mse_patch, (W, H), interpolation=cv2.INTER_NEAREST)
                            mse_norm = (mse_resized - mse_resized.min()) / (mse_resized.max() - mse_resized.min() + 1e-8)
                            mse_uint8 = (mse_norm * 255).astype(np.uint8)
                            mse_color = cv2.applyColorMap(mse_uint8, cv2.COLORMAP_JET)
                            cv2.imwrite(str(sub.joinpath(f"mse_error_stage_{s+1}.png")), mse_color)
                        # Save patch-level SSIM error heatmap if available
                        if ssim_error_maps_np[s] is not None:
                            ssim_patch = ssim_error_maps_np[s][i]  # [ph, pw]
                            H, W = image_np_i.shape[:2]
                            ssim_resized = cv2.resize(ssim_patch, (W, H), interpolation=cv2.INTER_NEAREST)
                            ssim_norm = (ssim_resized - ssim_resized.min()) / (ssim_resized.max() - ssim_resized.min() + 1e-8)
                            ssim_uint8 = (ssim_norm * 255).astype(np.uint8)
                            ssim_color = cv2.applyColorMap(ssim_uint8, cv2.COLORMAP_JET)
                            cv2.imwrite(str(sub.joinpath(f"ssim_error_stage_{s+1}.png")), ssim_color)

                    # Overlay last-stage points if available
                    if xys_list is not None:
                        H, W = image_np_i.shape[:2]
                        overlay = image_np_i.copy()
                        xys_i = xys_list[i].detach().cpu().numpy()
                        xs = np.rint((xys_i[:, 0] + 1.0) * 0.5 * (W - 1)).astype(np.int32)
                        ys = np.rint((xys_i[:, 1] + 1.0) * 0.5 * (H - 1)).astype(np.int32)
                        xs = np.clip(xs, 0, W - 1)
                        ys = np.clip(ys, 0, H - 1)
                        overlay[ys, xs] = np.array([255, 0, 0], dtype=np.uint8)
                        cv2.imwrite(str(sub.joinpath("image_points.png")), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        self.model.train()


    def _validation_loader(self):
        loader = self.trainer.val_dataloaders
        if isinstance(loader, (list, tuple)):
            if len(loader) != 1:
                raise RuntimeError("Exactly one frozen validation loader is required")
            loader = loader[0]
        return loader

    def _checkpoint_identity(self):
        identity = training_identity(self.config)
        identity["recipe"] = {"seed": self.seed_value, "batch_size": self.batch_size_forward,
                              "num_iterations": self.total_num_steps,
                              "gradient_checkpointing": self.enable_gradient_checkpointing,
                              "precision": str(self.trainer.precision),
                              "accumulate_grad_batches": self.trainer.accumulate_grad_batches,
                              "datasets": self._data_identity}
        return identity

    def on_save_checkpoint(self, checkpoint):
        identity = self._checkpoint_identity()
        if identity != self._identity:
            raise RuntimeError("Production sources, native installation or recipe changed during training")
        if self._last_validated_step != int(checkpoint["global_step"]):
            raise RuntimeError("Full checkpoint requires a completed frozen validation boundary")
        checkpoint["training_run"] = {"initialization": self._initialization_proof,
                                      "validation_origin": "current_run",
                                      "last_validated_step": self._last_validated_step,
                                      "validation_count": int(self.config["valid_data"]["max_valid_num"])}
        if self.quantized_hard:
            if self._quantization_calibration_proof is None:
                raise RuntimeError("Full quantized checkpoint requires verified calibration provenance")
            checkpoint["training_run"]["quantization_calibration"] = self._quantization_calibration_proof
            if self._shared_only_steps is not None:
                from train.quantization.checkpoint import staged_quantization_state
                state = staged_quantization_state(checkpoint, self)
                if (int(checkpoint["global_step"]) > self._shared_only_steps
                        and state["shared_lock_sha256"] != self._shared_lock_sha256):
                    raise RuntimeError("Offset training changed the locked shared range")
                self._shared_lock_sha256 = state["shared_lock_sha256"]
                checkpoint["training_run"]["quantization_stage"] = state
        checkpoint["production_version"] = VERSION
        checkpoint["training_identity"] = identity
        checkpoint["model_config"] = self.config["model"]
        checkpoint["active_stage"] = self.cur_stage
        checkpoint["next_data_epoch"] = int(self.current_epoch) + 1
        checkpoint["rank_rng"] = gather_rng({
            "train_generator": self.trainer.train_dataloader.generator.get_state(),
            "val_generator": self._validation_loader().generator.get_state(),
            "next_data_epoch": int(self.current_epoch) + 1})

    def on_load_checkpoint(self, checkpoint):
        identity = self._checkpoint_identity()
        if checkpoint.get("production_version") != VERSION or checkpoint.get("training_identity") != identity:
            raise RuntimeError("Checkpoint production version, sources, native library or recipe mismatch")
        step = checkpoint.get("global_step")
        stage = checkpoint.get("active_stage")
        states = checkpoint.get("rank_rng")
        expected_stage = self._expected_stage(step) if type(step) is int else -1
        if (type(step) is not int or step <= 0 or self.total_num_steps <= 0
                or step % self.total_num_steps or type(stage) is not int or stage != expected_stage
                or not isinstance(states, list) or len(states) != int(self.trainer.world_size)
                or any(not isinstance(row, dict) or set(row) != {"python", "numpy", "torch", "cuda", "rank", "train_generator", "val_generator", "next_data_epoch"}
                       for row in states)
                or [row["rank"] for row in states] != list(range(int(self.trainer.world_size)))
                or any(row["next_data_epoch"] != checkpoint.get("next_data_epoch")
                       or not all(isinstance(row[key], torch.Tensor) for key in ("torch", "cuda", "train_generator", "val_generator"))
                       for row in states)
                or len(checkpoint.get("optimizer_states", [])) != 1
                or len(checkpoint.get("lr_schedulers", [])) != 1 or not checkpoint.get("loops")):
            raise RuntimeError("Incomplete native epoch/optimizer/scheduler/RNG checkpoint")
        optimizer = checkpoint["optimizer_states"][0]
        meta = checkpoint.get("training_run", {})
        proof = meta.get("initialization")
        scheduler = checkpoint["lr_schedulers"][0]
        epochs = step // self.total_num_steps
        parent_view = checkpoint is getattr(self, "_verified_phase2_view", None)
        validation_origin = "parent_original_manifest" if parent_view else "current_run"
        if (step < self.training_config.get("start_step", 0) or step > self.training_config["end_step"]
                or checkpoint["epoch"] != epochs - 1 or meta.get("last_validated_step") != step
                or meta.get("validation_origin") != validation_origin
                or meta.get("validation_count") != int(self.config["valid_data"]["max_valid_num"])
                or not optimizer.get("state")
                or [g["lr"] for g in optimizer["param_groups"]] != scheduler.get("_last_lr")
                or scheduler.get("last_epoch") != epochs
                or checkpoint["loops"]["fit_loop"]["epoch_progress"]["current"]["processed"] != epochs):
            raise RuntimeError("Incomplete validation, optimizer, scheduler or epoch boundary")
        initialization = self.config.get("initialization", {})
        if self.quantized_hard:
            from train.quantization.checkpoint import validate_quantized_resume
            validate_quantized_resume(checkpoint, initialization, self)
        elif initialization.get("mode", "none") == "nn_only":
            if (not isinstance(proof, dict) or proof.get("checkpoint_sha256") != initialization["sha256"]
                    or proof.get("policy") != initialization["policy"]
                    or proof.get("original_full_state_validated") is not True
                    or proof.get("optimizer_scheduler_loops_rng_restored") is not False):
                raise RuntimeError("Checkpoint NN-only ancestry differs from this experiment")
        elif initialization.get("mode") == "full_state_fork":
            if (not isinstance(proof, dict) or proof.get("checkpoint_sha256") != initialization["sha256"]
                    or proof.get("parent_global_step") != self.training_config["start_step"]
                    or proof.get("optimizer_scheduler_loops_payload_preserved") is not True
                    or proof.get("rng_source_ranks") != list(range(int(self.trainer.world_size)))):
                raise RuntimeError("Checkpoint does not retain the original Phase 2 optimizer/loops/RNG ancestry")
        elif proof is not None:
            raise RuntimeError("Checkpoint contains unexpected external ancestry")
        self._verified_phase2_view = None
        self._initialization_proof = proof
        self._last_validated_step = step
        self._resume_observation = (len(optimizer["state"]),
                                    [group["lr"] for group in optimizer["param_groups"]])
        self._identity = identity
        self.cur_stage = stage
        self._resume_step = step
        self._resume_data_epoch = checkpoint["next_data_epoch"]
        if (type(checkpoint.get("epoch")) is not int or type(self._resume_data_epoch) is not int
                or self._resume_data_epoch != checkpoint["epoch"] + 1):
            raise RuntimeError("Checkpoint data epoch mismatch")
        self._resume_rng = states[int(self.global_rank)]
        restore_rng(self._resume_rng)
