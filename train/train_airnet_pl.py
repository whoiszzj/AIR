"""AIR training entry point. --describe resolves the recipe without Torch/data/CUDA."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.configuration import canonical, resolve_config


def cli_bool(value):
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("expected true/false or 1/0")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=ROOT / "configs/phase1_ps7_pretrain.json")
    p.add_argument("--workspace")
    p.add_argument("--data", default="workspace/index", help="Index directory created by train.readable_index")
    p.add_argument("--describe", action="store_true", help="Print resolved settings; never start training")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", "--checkpoint", dest="resume", help="Full checkpoint from this workspace")
    group.add_argument("--init-from", help="Previous phase checkpoint with its .sha256 sidecar")
    p.add_argument("--patch-size", type=int)
    p.add_argument("--batch-size", "--batch_size_forward", dest="batch_size", type=int)
    p.add_argument("--accumulate-grad-batches", "--gradient_accumulation_steps", type=int)
    p.add_argument("--max-epochs", "--max_epochs", type=int)
    p.add_argument("--steps-per-epoch", "--num_iterations", type=int)
    p.add_argument("--num-nodes", "--num_nodes", type=int)
    p.add_argument("--devices", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--log-every", "--log_every", type=int)
    p.add_argument("--vis-every", "--vis_every", type=int)
    p.add_argument("--num-vis-images", "--num_vis_images", type=int)
    p.add_argument("--num-sanity-val-steps", "--num_sanity_val_steps", type=int)
    p.add_argument("--enable_gradient_checkpointing", dest="gradient_checkpointing", type=cli_bool)
    p.add_argument("--enable_mixed_precision", type=cli_bool)
    p.add_argument("--enable_tensorboard", dest="tensorboard", type=cli_bool)
    return p


def effective_config(args):
    keys = ("patch_size", "batch_size", "accumulate_grad_batches", "max_epochs", "steps_per_epoch", "num_nodes",
            "devices", "seed", "log_every", "vis_every", "num_vis_images", "num_sanity_val_steps",
            "gradient_checkpointing", "tensorboard")
    overrides = {key: getattr(args, key) for key in keys}
    if args.enable_mixed_precision is not None:
        overrides["precision"] = "16-mixed" if args.enable_mixed_precision else "32-true"
    config = resolve_config(args.config, overrides, init_from=args.init_from)
    if not args.describe:
        from train.readable_index import bind_indices
        bind_indices(config, args.data)
        init = config["initialization"]
        if init["mode"] != "none":
            if args.resume:
                saved = json.loads((Path(args.workspace) / "config.json").read_text())["initialization"]
                init.update(checkpoint=saved["checkpoint"], sha256=saved["sha256"])
            elif not init.get("checkpoint"):
                raise ValueError("Use --init-from with the previous phase checkpoint")
            else:
                path = Path(init["checkpoint"]).resolve(strict=True)
                digest = path.with_suffix(path.suffix + ".sha256").read_text().strip()
                if len(digest) != 64 or init.get("sha256", digest) != digest:
                    raise ValueError("Parent SHA256 differs from its configuration or sidecar")
                init.update(checkpoint=str(path), sha256=digest)
    return config


def save_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Workspace already contains different effective inputs: {path}")
        return
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def run(args, config):
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from pytorch_lightning.plugins.environments import SLURMEnvironment
    from pytorch_lightning.strategies import DDPStrategy
    from train.checkpoint import FullCheckpointIO, Phase2CheckpointIO, initialize_model, training_identity, verify_frozen_sources
    from train.dataloader import build_train_dataloader, build_valid_dataloader
    from train.pl_module import AIRNetLightningModule

    torch.multiprocessing.set_start_method("spawn", force=True)
    t = config["training"]
    if seal := os.environ.get("AIRNET_RELEASE_SHA256"):
        verify_frozen_sources(ROOT, seal)
    training_identity(config)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires the configured GPU allocation")
    world = t["num_nodes"] * t["devices"]
    slurm = os.environ.get("SLURM_JOB_ID")
    if slurm is not None and (not slurm.isdigit() or int(os.environ["SLURM_NTASKS"]) != world):
        raise RuntimeError("SLURM allocation and effective topology differ")

    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    checkpoints = workspace / "checkpoints"
    if args.resume is None and any(checkpoints.glob("*.ckpt")):
        raise RuntimeError("Existing checkpoints require explicit own full-state --resume")
    if args.resume is not None:
        resume = Path(args.resume).resolve(strict=True)
        if not resume.is_file() or not resume.is_relative_to(checkpoints):
            raise RuntimeError("Resume checkpoint must belong to this workspace/checkpoints")
    else:
        resume = None
    manifest_path = workspace / "validation_manifest.json"
    if resume is not None and (not manifest_path.is_file() or not (workspace / "config.json").is_file()):
        raise RuntimeError("Resume requires the original workspace configuration and validation manifest")
    if not config["valid_data"].get("manifest") and manifest_path.is_file():
        config["valid_data"]["manifest"] = str(manifest_path)

    pl.seed_everything(t["seed"], workers=True)
    module = AIRNetLightningModule(config, str(workspace),
                                  enable_gradient_checkpointing=t["gradient_checkpointing"],
                                  log_every=t["log_every"], vis_every=t["vis_every"],
                                  num_vis_images=t.get("num_vis_images", 32), seed=t["seed"],
                                  num_iterations=t["steps_per_epoch"], batch_size_forward=t["batch_size"],
                                  initialize_from_config=resume is None)
    train_loader = build_train_dataloader(config["train_data"], t["batch_size"], owner=module)
    val_loader = build_valid_dataloader(config["valid_data"], 1, owner=module)
    train_count = len(train_loader.dataset)
    batches_per_epoch = t["steps_per_epoch"] * t["accumulate_grad_batches"]
    if ((train_count + world - 1) // world) // t["batch_size"] < batches_per_epoch:
        raise RuntimeError("Training pool cannot supply one full logical epoch on each rank")
    module._data_identity = {"train_count": train_count,
                             "train_items": canonical(train_loader.dataset.items),
                             "validation_items": canonical(val_loader.dataset.items)}
    if module.quantized_hard:
        module._quantization_training_items = train_loader.dataset.items
    if not config["valid_data"].get("manifest"):
        manifest = {"schema_version": 1, "items": val_loader.dataset.items}
        manifest["sha256"] = canonical(manifest)
        save_once(manifest_path, manifest)
        config["valid_data"]["manifest"] = str(manifest_path)
    if resume is None and config["initialization"]["mode"] == "nn_only":
        module._initialization_proof = initialize_model(module.model, config, module._data_identity)
    save_once(workspace / "config.json", config)

    logger = TensorBoardLogger(save_dir=str(workspace / "tensorboard_logs"), name="") if t["tensorboard"] else False
    callbacks = [ModelCheckpoint(dirpath=str(checkpoints), filename="step_{step:08d}",
                                 auto_insert_metric_name=False, save_top_k=-1,
                                 every_n_epochs=1, save_on_train_epoch_end=True)]
    if logger:
        callbacks.insert(0, LearningRateMonitor(logging_interval="step"))
    if resume is None and config["initialization"].get("mode") == "full_state_fork":
        resume = Path(config["initialization"]["checkpoint"])
        plugins = [Phase2CheckpointIO(workspace, module)]
    else:
        plugins = [FullCheckpointIO(workspace)]
    if slurm is not None:
        plugins.append(SLURMEnvironment(auto_requeue=False))
    strategy = DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=False) if world > 1 else "auto"
    trainer = pl.Trainer(default_root_dir=str(workspace),
                         max_epochs=t["end_step"] // t["steps_per_epoch"], max_steps=-1,
                         limit_train_batches=batches_per_epoch, check_val_every_n_epoch=1,
                         accelerator="gpu", devices=t["devices"], num_nodes=t["num_nodes"],
                         strategy=strategy, accumulate_grad_batches=t["accumulate_grad_batches"],
                         precision=t["precision"], log_every_n_steps=t["log_every"],
                         logger=logger, callbacks=callbacks, enable_progress_bar=False,
                         plugins=plugins, use_distributed_sampler=False,
                         num_sanity_val_steps=t.get("num_sanity_val_steps", 0))
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=str(resume) if resume is not None else None)


def main():
    p = parser()
    args = p.parse_args()
    os.environ.setdefault("AIRNET_CODE_ROOT", str(ROOT))
    if not args.describe and not args.workspace:
        p.error("--workspace is required for training")
    try:
        config = effective_config(args)
    except (OSError, ValueError) as error:
        p.error(str(error))
    if args.describe:
        print(json.dumps({"effective_config": config, "config_sha256": canonical(config),
                          "training_started": False, "submitted_jobs": 0}, ensure_ascii=False, indent=2))
    else:
        run(args, config)


if __name__ == "__main__":
    main()
