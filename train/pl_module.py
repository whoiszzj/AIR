import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Sequence

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torch.distributed as dist
from fused_ssim import fused_ssim

from model.airnet import AIRNet
from train.utils import build_optimizer, build_lr_scheduler, compute_psnr
from train.losses import ConfidenceRegularization, Ramp, confidence_loss, stage_for_update, STAGE_STARTS
from train.checkpoint import VERSION, training_identity, gather_rng, restore_rng
from train.dataloader import reset_train_iterator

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
        batch_size_forward: int = 5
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
        self.cur_stage = 0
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
        self.model = AIRNet(**self.config["model"])  # type: ignore[index]
        
        self.head_num = self.config["model"]["head_num"]
        assert self.head_num == self.max_stage + 1, f"head_num must be equal to max_stage + 1, but got {self.head_num} != {self.max_stage + 1}"
        
        if self.enable_gradient_checkpointing:
            self.model.enable_gradient_checkpointing()

        # convert to sync batch norm
        self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

        self.total_num_steps: int = int(num_iterations) if num_iterations is not None else 0

        # visualization cache
        self._vis_batches: Optional[List[Dict[str, Any]]] = None



    def update_stage(self):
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

    def on_train_batch_start(self, batch, batch_idx):
        self.update_stage()

    def data_epoch(self):
        if self._resume_data_epoch is not None and int(self.global_step) == self._resume_step:
            return self._resume_data_epoch
        return int(self.current_epoch)

                
    def on_train_start(self) -> None:
        """Rank-0: prepare visualization batches, save GT once, and run initial visualization."""
        if self.trainer is not None and self.trainer.is_global_zero and self.vis_every > 0:
            try:
                self.prepare_vis_batches(self.config["valid_data"], 1)  # type: ignore[index]
            except Exception:
                raise Exception("Visualization preparation failed")
            try:
                # run an initial visualization before any training step (epoch=0, step=0)
                self.visualize_epoch_step(epoch=0, epoch_step=0, batch_size_forward=1)
            except Exception:
                raise Exception("Initial visualization failed")
        self._identity = self._checkpoint_identity()
        if self._resume_rng is not None:
            restore_rng(self._resume_rng)
            optimizer = self.trainer.optimizers[0]
            observation = (len(optimizer.state), [group["lr"] for group in optimizer.param_groups])
            if (observation != self._resume_observation or int(self.global_step) != self._resume_step
                    or int(self.current_epoch) != self._resume_data_epoch):
                raise RuntimeError("Trainer did not restore the complete optimizer, LR, loops and data epoch")

    def configure_optimizers(self):
        """Retain the original AdamW groups and epoch-based SequentialLR."""
        optimizer = build_optimizer(self.model, self.config["optimizer"])  # type: ignore[index]
        lr_scheduler = build_lr_scheduler(optimizer, self.config["lr_scheduler"])  # type: ignore[index]
        # keep a handle for state restore
        self._lr_scheduler_obj = lr_scheduler
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }



    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Single training step computing loss and logging metrics."""
        image: torch.Tensor = batch["image"].to(self.device)
        outputs = self.model(image, stage=self.cur_stage)

        objective = confidence_loss(outputs["confidence_stages"], image, ssim_fn=fused_ssim,
                                    completed_steps=int(self.global_step),
                                    regularization=self.regularization, stage_starts=self.stage_starts)
        loss = objective.total
        loss_stage = {f"loss/rgb_{i}": term for i, term in enumerate(objective.rgb)}
        loss_stage["loss/aux"] = sum(objective.color_aux)
        loss_stage["loss/count"] = sum(weight * term for weight, term in zip(objective.weights, objective.count))
        with torch.no_grad():
            # metrics for debug
            should_log = ((self.global_step + 1) % self.log_every == 0)
            if should_log:

                self.log("train/G-Res", outputs['gaussian_num'].mean()/(image.shape[2]*image.shape[3]), on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)
                self.log("train/RUsage", outputs['router_usage'].mean(), on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)
                
                self.log("loss/total", loss, on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)
                
                for k, v in loss_stage.items():
                    self.log(k, v, on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)
                psnr_stage = {}
                for i, stage_outputs in enumerate(outputs["stage_results"]):
                    psnr_stage[f"train/psnr_{i}"] = compute_psnr(stage_outputs["image"], image).mean()
                    self.log(f"train/conf_mean_{i}", stage_outputs["confidence"].mean(),
                             on_step=True, on_epoch=False, sync_dist=True, prog_bar=True)
                        
                for k, v in psnr_stage.items():
                    self.log(k, v, on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)

        return loss
    
    def on_train_epoch_start(self):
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
    # Purpose: Reset per-epoch validation accumulators to enable a single distributed sync at epoch end.
    def _reset_val_accumulators(self):
        self._validation_paths = (None, 0.1, 0.2, 0.3, 0.4, 0.5)
        self._val_sum = torch.zeros((7, self.cur_stage + 1, 3), dtype=torch.float64, device=self.device)
        self._val_count = torch.zeros(7, dtype=torch.int64, device=self.device)


    # Purpose: Ensure accumulators are initialized before validation batches run.
    def on_validation_epoch_start(self) -> None:
        """Initialize validation accumulators for a single all_reduce in epoch end."""
        self._reset_val_accumulators()

    def validation_step(self, batch, batch_idx):
        image = batch["image"].to(self.device)
        for path_index, threshold in enumerate(self._validation_paths):
            stages = self.model(image, stage=self.cur_stage, threshold=threshold)["confidence_stages"]
            self._val_count[path_index] += image.shape[0]
            for index, row in enumerate(stages):
                self._val_sum[path_index, index, 0] += compute_psnr(row.image, image).double().sum()
                self._val_sum[path_index, index, 1] += row.cumulative_count.double().sum()
                self._val_sum[path_index, index, 2] += row.confidence.flatten(1).double().mean(1).sum()
                if threshold is None:
                    self._val_sum[6, index, 0] += compute_psnr(row.unweighted_image, image).double().sum()
                    self._val_sum[6, index, 1:] = self._val_sum[0, index, 1:]
            if threshold is None:
                self._val_count[6] += image.shape[0]



    def on_validation_epoch_end(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self._val_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(self._val_count, op=dist.ReduceOp.SUM)
        expected = int(self.config["valid_data"]["max_valid_num"])
        if not self.trainer.sanity_checking and not torch.all(self._val_count == expected):
            raise RuntimeError("Validation must visit every frozen image once on each path")
        means = self._val_sum / self._val_count.clamp_min(1).view(-1, 1, 1)
        for path_index, label in enumerate(("soft", "hard_0.1", "hard_0.2", "hard_0.3", "hard_0.4", "hard_0.5", "color_only_same_gaussians")):
            for index in range(self.cur_stage + 1):
                for field, value in zip(("psnr", "points", "confidence"), means[path_index, index]):
                    self.log(f"val/{label}/{field}_{index}", value, on_step=False, on_epoch=True,
                             sync_dist=True, reduce_fx="mean", prog_bar=False)
                if path_index == 0:
                    self.log(f"val/psnr_{index}", means[0, index, 0], on_step=False, on_epoch=True,
                             sync_dist=True, reduce_fx="mean", prog_bar=False)
        self.print("[Validation] " + ", ".join(f"PSNR{i + 1}={float(value):.6f}" for i, value in enumerate(means[0, :, 0])))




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

                quant_image: Optional[torch.Tensor] = out.get("quant_image", None)
                quant_loss: Optional[torch.Tensor] = out.get("quant_loss", None)
                quant_img: Optional[torch.Tensor] = None
                psnr_q: Optional[torch.Tensor] = None
                if quant_image is not None:
                    quant_img = quant_image.clamp(0, 1)
                    psnr_q = compute_psnr(quant_img, image)

                # Scalar tensors for global stats
                gaussians_num = out["gaussian_num"].detach().cpu().numpy()
                router_usage = out["router_usage"].detach().cpu().numpy()

                # xys may be list[Tensor] or None; only used to visualize last-stage points
                xys_list = out.get("xys", None)

                # Convert tensors to numpy for saving
                image_np = image.clamp(0, 1).detach().cpu().numpy()                # [B,3,H,W]
                imgs_np: List[np.ndarray] = [img.detach().cpu().numpy() for img in imgs]
                quant_np: Optional[np.ndarray] = None
                if quant_img is not None:
                    quant_np = quant_img.detach().cpu().numpy()

                # Error maps per stage: [B,1,H,W] -> numpy
                error_maps_np: List[np.ndarray] = [
                    (imgs[s] - image).pow(2).mean(dim=1, keepdim=True).detach().cpu().numpy()
                    for s in range(num_stages)
                ]
                quant_error_np: Optional[np.ndarray] = None
                if quant_img is not None:
                    quant_error_np = (quant_img - image).pow(2).mean(dim=1, keepdim=True).detach().cpu().numpy()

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
                    if psnr_q is not None:
                        info_dict["psnr_q"] = float(psnr_q[i])
                    if quant_loss is not None:
                        try:
                            if quant_loss.numel() == 1:
                                info_dict["vq"] = float(quant_loss.detach().cpu().item())
                            elif quant_loss.shape[0] == image.shape[0]:
                                info_dict["vq"] = float(quant_loss[i].detach().cpu().item())
                            else:
                                info_dict["vq"] = float(quant_loss.mean().detach().cpu().item())
                        except Exception:
                            pass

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

                    # Save quantization render/error if available
                    if quant_np is not None:
                        quant_np_i = (quant_np[i].transpose(1, 2, 0) * 255).astype(np.uint8)
                        cv2.imwrite(str(sub.joinpath("render_quant.jpg")), cv2.cvtColor(quant_np_i, cv2.COLOR_RGB2BGR))
                        if quant_error_np is not None:
                            qerr_i = quant_error_np[i][0]
                            qerr_norm = (qerr_i - qerr_i.min()) / (qerr_i.max() - qerr_i.min() + 1e-8)
                            qerr_uint8 = (qerr_norm * 255).astype(np.uint8)
                            qerr_color = cv2.applyColorMap(qerr_uint8, cv2.COLORMAP_JET)
                            cv2.imwrite(str(sub.joinpath("error_quant.png")), qerr_color)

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
        expected_stage = sum(step > boundary for boundary in self.stage_starts[1:]) if type(step) is int else -1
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
