"""Range calibration for the final, physically pruned hard/raw Gaussian union.

This is part of an explicitly allocated training run, never a GPU preflight.
Training/validation loaders and their worker lifecycle are not replaced.
"""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from train.checkpoint import capture_rng, restore_rng
from train.configuration import canonical
from train.dataloader import TrainImageDataset, TrainCollate, seed_worker


CHANNELS = ("offset_x", "offset_y", "scale_x", "scale_y", "rotation", "Y", "Cr", "Cb")


def calibration_manifest(items, config, pool_sha256):
    count, seed = config["sample_count"], config["seed"]
    if type(count) is not int or not 0 < count <= len(items) or type(seed) is not int:
        raise ValueError("Calibration requires an explicit feasible training sample count and seed")
    indices = random.Random(seed).sample(range(len(items)), count)
    value = {"schema_version": 1, "kind": "AIR_TRAIN_PRUNED_QUANT_CALIBRATION_ITEMS_V1",
             "sample_count": count, "seed": seed, "pool_count": len(items),
             "pool_items_sha256": pool_sha256, "indices": indices,
             "items": [items[i] for i in indices], "replacement": False,
             "validation_images_used": False}
    return {**value, "sha256": canonical(value)}


def _write_once(root, name, value):
    root = root.resolve(strict=True)
    path = root / name
    if path.is_symlink() or path.resolve().parent != root:
        raise RuntimeError("Calibration output must be an owned physical workspace file")
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Existing calibration input/proof differs: {path}")
        return
    temporary = root / f".{name}.{os.getpid()}.tmp"
    if temporary.is_symlink() or temporary.resolve().parent != root:
        raise RuntimeError("Unexpected calibration temporary path")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Both absolute paths have just been verified inside this owned directory.
    temporary.replace(path)


class _CalibrationDataset(TrainImageDataset):
    """Only this rank's small subset is sent to workers; no model/owner capture."""
    def __init__(self, manifest, rank, world):
        self.ordinals = list(range(rank, manifest["sample_count"], world))
        self.items = [dict(manifest["items"][i]) for i in self.ordinals]
        self.read_failure_handler = None  # never replace a selected calibration image

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["calibration_ordinal"] = self.ordinals[index]
        return item


class _CalibrationCollate:
    def __init__(self, data_config, seed):
        self.original = TrainCollate(data_config)
        self.seed = seed

    def __call__(self, batch):
        if len(batch) != 1:
            raise RuntimeError("Calibration has one deterministic augmentation per selected image")
        ordinal = batch[0]["calibration_ordinal"]
        # CPU-only state capture: worker processes must never initialize CUDA.
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            seed = (self.seed + ordinal * 1000003) % (2 ** 32)
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            result = self.original(batch)
            result["calibration_ordinal"] = ordinal
            return result
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])


def _verify_proof(proof, identity):
    payload = {key: value for key, value in proof.items() if key != "sha256"}
    if (proof.get("schema_version") != 1 or proof.get("kind") != "AIR_PRUNED_HARD_QUANT_CALIBRATION_V1"
            or proof.get("optimizer_updates") != 0 or proof.get("validation_images_used") is not False
            or proof.get("training_pool_not_restricted_to_calibration_subset") is not True
            or proof.get("sha256") != canonical(payload) or proof.get("identity") != identity
            or proof.get("processed_images") != identity["sample_count"]
            or proof.get("retained_gaussians", 0) <= 0
            or proof.get("channels") != list(CHANNELS)
            or proof.get("target") != "pruned_hard_raw"):
        raise RuntimeError("Incomplete or mismatched quantization calibration proof")
    lower, upper = torch.tensor(proof["lower"], dtype=torch.float64), torch.tensor(proof["upper"], dtype=torch.float64)
    if (lower.shape != (8,) or upper.shape != (8,) or not torch.isfinite(lower).all()
            or not torch.isfinite(upper).all() or torch.any(upper < lower)):
        raise RuntimeError("Invalid calibrated quantization bounds")
    return lower, upper


def _import_calibration(cfg, identity):
    """Bind a pinned, completed step-zero measurement to this run, without new forwards."""
    ref = cfg["calibration"]["reuse"]
    path = Path(ref["path"])
    if not path.is_file() or path.resolve(strict=True) != path:
        raise RuntimeError("Calibration reuse requires its sealed physical source proof")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["file_sha256"]:
        raise RuntimeError("Pinned calibration source proof SHA256 mismatch")
    original = json.loads(data)
    source_identity = original["identity"]
    source_config = {**cfg, "calibration": {k: v for k, v in cfg["calibration"].items() if k != "reuse"}}
    # The immutable source proof pins its original run; deployment verifies both source closures.
    _verify_proof(original, {**identity, "quantization_config_sha256": canonical(source_config),
                            "training_identity_sha256": source_identity["training_identity_sha256"]})
    if "reused_from" in original:
        raise RuntimeError("Calibration reuse must refer to the original measurement")
    imported = {**original, "identity": identity, "reused_from": {
        "proof_sha256": original["sha256"], "proof_file_sha256": ref["file_sha256"],
        "training_identity_sha256": source_identity["training_identity_sha256"], "new_forwards": 0,
    }}
    imported.pop("sha256")
    return {**imported, "sha256": canonical(imported)}


@torch.no_grad()
def calibrate_quantization(module):
    """Run/reuse approved training-subset min/max; own resume never recalibrates."""
    cfg = module.config["quantization"]
    cal = cfg["calibration"]
    if cfg["target"] != "pruned_hard_raw" or not module.model.quantize:
        raise RuntimeError("Only post-pruning hard/raw quantization can be calibrated")
    # Use metadata only; never iterate the Trainer's loader during calibration.
    items = getattr(module, "_quantization_training_items", None)
    if not isinstance(items, list) or len(items) != module._data_identity["train_count"]:
        raise RuntimeError("Calibration requires the already-verified training item metadata")
    manifest = calibration_manifest(items, cal, module._data_identity["train_items"])
    workspace = Path(module.workspace).resolve(strict=True)
    root = workspace / "quantization"
    if root.is_symlink() or root.resolve().parent != workspace:
        raise RuntimeError("Calibration directory must belong physically to the workspace")
    step, own_resume = int(module.global_step), module._resume_step is not None
    if (module.training_config["start_step"] != 0
            or (own_resume and not 0 < step == module._resume_step <= module.training_config["end_step"])
            or (not own_resume and (step != 0 or int(module.current_epoch) != 0
                                    or module.trainer.optimizers[0].state))):
        raise RuntimeError("Calibration requires local step zero or a complete own quantized resume")
    parent_proof = module._initialization_proof
    if (not isinstance(parent_proof, dict) or parent_proof.get("mode") != "nn_only"
            or parent_proof.get("original_full_state_validated") is not True
            or parent_proof.get("optimizer_scheduler_loops_rng_restored") is not False
            or parent_proof.get("checkpoint_sha256") != module.config["initialization"]["sha256"]):
        raise RuntimeError("Calibration requires the verified floating weights-only initialization")
    rank, world = int(module.global_rank), int(module.trainer.world_size)
    if world != (dist.get_world_size() if dist.is_initialized() else 1) or manifest["sample_count"] % world:
        raise RuntimeError("Calibration requires equal partitions across the configured rank topology")
    manifest_path = root / "calibration_items.json"
    if not own_resume:
        root.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            _write_once(root, manifest_path.name, manifest)
        if dist.is_initialized():
            dist.barrier()
    if manifest_path.is_symlink() or not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Calibration requires the original training sample manifest on every rank")
    identity = {"manifest_sha256": manifest["sha256"], "sample_count": manifest["sample_count"],
                "parent_sha256": module.config["initialization"]["sha256"],
                "quantization_config_sha256": canonical(cfg),
                "training_identity_sha256": canonical(module._identity),
                "selection": module.training_config["selection"],
                "target": "pruned_hard_raw", "world_size": world, "calibration_local_step": 0,
                "threshold_clock": "selected_image_ordinal from zero; no optimizer update"}
    proof_path = root / "calibration.json"
    if proof_path.is_symlink():
        raise RuntimeError("Calibration proof must be a physical workspace file")
    exists = [proof_path.exists() if rank == 0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(exists, src=0)
    if own_resume and not exists[0]:
        raise RuntimeError("Own quantized resume requires its original completed calibration proof")
    imported = _import_calibration(cfg, identity) if "reuse" in cal else None
    if exists[0] or imported is not None:
        if not exists[0]:
            if rank == 0:
                _write_once(root, proof_path.name, imported)
            if dist.is_initialized():
                dist.barrier()
        proof = json.loads(proof_path.read_text())
        lower, upper = _verify_proof(proof, identity)
        if imported is not None and proof != imported:
            raise RuntimeError("Workspace proof differs from the pinned imported calibration")
        if own_resume:
            if proof != module._quantization_calibration_proof:
                raise RuntimeError("Restored checkpoint calibration proof differs from its workspace")
        else:
            module.model.gaussian_codec.initialize_ranges(lower, upper)
        module._quantization_calibration_proof = proof
        event = {"event": "quantization_calibration_reused", "proof_sha256": proof["sha256"],
                 "own_resume": own_resume, "new_forwards": 0}
        if imported is not None:
            event["source_proof_sha256"] = proof["reused_from"]["proof_sha256"]
            if rank == 0:
                print(f"[Quant] Reusing pinned step-zero min/max {event['source_proof_sha256']} (0 new forwards)", flush=True)
        module._record("startup", event, all_ranks=True)
        return
    if rank == 0:
        print(f"[Quant] Calibrating at step 0 on {manifest['sample_count']:,} training images (min/max)", flush=True)
    from model.quantize import rgb_to_ycrcb
    workers = cal["num_workers"]
    loader = DataLoader(_CalibrationDataset(manifest, rank, world), batch_size=1, shuffle=False,
                        num_workers=workers, collate_fn=_CalibrationCollate(module.config["train_data"], cal["seed"]),
                        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cal["seed"] + rank),
                        pin_memory=True, persistent_workers=False,
                        **({"multiprocessing_context": "spawn"} if workers else {}))
    states, was_training = capture_rng(), module.model.training
    versions = {name: p._version for name, p in module.model.named_parameters() if not name.startswith("gaussian_codec.")}
    lower = torch.full((8,), float("inf"), dtype=torch.float64, device=module.device)
    upper = torch.full((8,), -float("inf"), dtype=torch.float64, device=module.device)
    counts = torch.zeros(2, dtype=torch.long, device=module.device)
    iterator = None
    try:
        module.model.eval()
        iterator = iter(loader)
        for batch in iterator:
            ordinal = int(batch["calibration_ordinal"])
            result = module.model.forward_hard(batch["image"].to(module.device, non_blocking=True), module.max_stage,
                                               module._selection(ordinal), collect_quant_parameters=True,
                                               quantize_output=False)
            rows = result["quant_parameters"][0]
            if rows.shape[0]:
                values = torch.cat((rows[:, :5], rgb_to_ycrcb(rows[:, 5:])), dim=-1).double()
                if not torch.isfinite(values).all():
                    raise RuntimeError("Nonfinite retained Gaussian parameters during calibration")
                lower = torch.minimum(lower, values.amin(0))
                upper = torch.maximum(upper, values.amax(0))
                counts[1] += rows.shape[0]
            counts[0] += 1
            if int(counts[0]) == 1 or int(counts[0]) % 1000 == 0:
                module._record("calibration_progress", {"images_on_rank": int(counts[0]),
                               "retained_gaussians_on_rank": int(counts[1])}, all_ranks=True)
        if dist.is_initialized():
            dist.all_reduce(lower, op=dist.ReduceOp.MIN)
            dist.all_reduce(upper, op=dist.ReduceOp.MAX)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        if int(counts[0]) != cal["sample_count"] or int(counts[1]) <= 0:
            raise RuntimeError("Calibration must cover all selected training images exactly once")
        proof = {"schema_version": 1, "kind": "AIR_PRUNED_HARD_QUANT_CALIBRATION_V1", "identity": identity,
                 "target": "pruned_hard_raw", "channels": list(CHANNELS),
                 "processed_images": int(counts[0]), "retained_gaussians": int(counts[1]),
                 "lower": lower.cpu().tolist(), "upper": upper.cpu().tolist(),
                 "range": "training-subset min/max; no quantiles", "validation_images_used": False,
                 "optimizer_updates": 0, "training_pool_not_restricted_to_calibration_subset": True}
        proof["sha256"] = canonical(proof)
        _verify_proof(proof, identity)
        if rank == 0:
            _write_once(root, "calibration.json", proof)
        if dist.is_initialized():
            dist.barrier()
        module.model.gaussian_codec.initialize_ranges(lower, upper)
        module._quantization_calibration_proof = proof
        if versions != {name: p._version for name, p in module.model.named_parameters() if not name.startswith("gaussian_codec.")}:
            raise RuntimeError("Calibration changed pretrained NN parameters")
        module._record("startup", {"event": "quantization_calibration_complete", "proof_sha256": proof["sha256"],
                                  "processed_images": int(counts[0]), "optimizer_updates": 0}, all_ranks=True)
    finally:
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        module.model.train(was_training)
        restore_rng(states)
