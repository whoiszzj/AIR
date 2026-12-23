import base64
import copy
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from pytorch_lightning.plugins.io import TorchCheckpointIO

from train.configuration import ADAPTATION_POLICY, QUANTIZATION_PARENT_POLICY, canonical, file_sha as file_sha256


VERSION = "confidence_v1"
GSPLAT_SOURCE_SHA256 = "9d0092f54cd294f894f83200eebf74881c7fc819a314ad6ab83a23b8322c8fd1"


def _installed_extension(distribution, name):
    """Verify the loaded binary against its installed wheel's RECORD."""
    path = Path(importlib.import_module(name).__file__).resolve(strict=True)
    if not path.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"{name} must come from the active environment")
    digest = file_sha256(path)
    expected = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    for entry in importlib.metadata.files(distribution) or ():
        if (entry.name == path.name and entry.locate().resolve() == path and entry.hash is not None
                and entry.hash.mode == "sha256" and entry.hash.value == expected):
            return digest
    raise RuntimeError(f"Missing or mismatched installation record for {name}. Rebuild from the local sources.")


def _native_identity(root):
    extension = importlib.import_module("gsplat.csrc")
    if importlib.import_module("gsplat.cuda._backend")._C is not extension:
        raise RuntimeError("gsplat must use the installed extension without runtime replacement")
    vendor = root / "submodules" / "gsplat"
    installed = Path(extension.__file__).resolve().parent.parent
    suffixes = {".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".inl"}
    inventory = {str(p.relative_to(vendor)): file_sha256(p) for p in (vendor / "gsplat").rglob("*")
                 if p.is_file() and p.suffix in suffixes}
    for name, digest in inventory.items():
        if not (installed / name).is_file() or file_sha256(installed / name) != digest:
            raise RuntimeError(f"Rebuild gsplat from submodules/gsplat. Installed source differs: {name}")
    inventory["setup.py"] = file_sha256(vendor / "setup.py")
    if len(inventory) != 657 or canonical(inventory) != GSPLAT_SOURCE_SHA256:
        raise RuntimeError("gsplat source inventory differs from the AIR renderer")
    ssim = root / "submodules" / "fused-ssim"
    wrapper = file_sha256(importlib.import_module("fused_ssim").__file__)
    if wrapper != file_sha256(ssim / "fused_ssim/__init__.py"):
        raise RuntimeError("Rebuild fused_ssim from submodules/fused-ssim")
    return {"gsplat.csrc": _installed_extension("gsplat", "gsplat.csrc"),
            "gsplat_sources": canonical(inventory), "fused_ssim": wrapper,
            "fused_ssim_cuda": _installed_extension("fused_ssim", "fused_ssim_cuda"),
            "fused_ssim_sources": canonical({name: file_sha256(ssim / name)
                                             for name in ("setup.py", "ext.cpp", "ssim.h", "ssim.cu")})}


def training_identity(config):
    root = Path(__file__).resolve().parents[1]
    sources = {str(path.relative_to(root)): file_sha256(path)
               for directory in (root / "model", root / "train", root / "utils") if directory.is_dir()
               for path in sorted(directory.rglob("*.py"))}
    native = _native_identity(root)
    for module in ("pytorch_lightning.loops.fit_loop", "pytorch_lightning.loops.training_epoch_loop"):
        sources[module] = file_sha256(importlib.import_module(module).__file__)
    identity = {"version": VERSION, "config": config, "sources": sources, "native": native,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "lightning": importlib.metadata.version("pytorch-lightning"),
                "python": list(sys.version_info[:2]), "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                "world_size": torch.distributed.get_world_size()
                if torch.distributed.is_initialized() else 1}
    if config["model"].get("quantize", False):
        version = importlib.metadata.version("constriction")
        if version != "0.4.2":
            raise RuntimeError("Parameter-rate validation requires constriction 0.4.2")
        identity["parameter_rate_codec"] = {
            "version": version, "extension_sha256": _installed_extension("constriction", "constriction.constriction")}
    return identity


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def gather_rng(extra=None):
    state = capture_rng()
    state["rank"] = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    state.update(extra or {})
    if not torch.distributed.is_initialized():
        return [state]
    states = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(states, state)
    return states


def verify_frozen_sources(root, expected_release):
    """Check the normal frozen source/input inventory before formal training."""
    root = Path(root).resolve(strict=True)
    release = json.loads((root / "release.json").read_text())
    if (release.get("sha256") != expected_release
            or canonical({k: v for k, v in release.items() if k != "sha256"}) != expected_release):
        raise RuntimeError("Frozen training source release seal mismatch")
    for name, digest in {**release["sources"], **release["inputs"]}.items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or file_sha256(path) != digest:
            raise RuntimeError(f"Frozen training source/input changed: {name}")
    return release


def resize_patchify_weights(weights, model):
    """Resize the four 7x7 patch projections, preserving every other tensor."""
    import torch.nn.functional as F
    current = model.state_dict()
    source_size, p = 7, 5
    if (model.head_num != 4 or len(model.gaussian_heads) != 4 or model.patch_size != p
            or set(weights) != set(current)):
        raise RuntimeError("Patch adaptation requires a four-head PS7 parent and a PS5 model")
    resize = set()
    for i, head in enumerate(model.gaussian_heads):
        key = f"gaussian_heads.{i}.scaffold.patchify.conv.weight"
        if (key not in current or tuple(weights[key].shape) != (64, 32, source_size, source_size)
                or tuple(current[key].shape) != (64, 32, p, p)
                or weights[key].dtype != torch.float32 or current[key].dtype != torch.float32):
            raise RuntimeError(f"Unexpected patch projection shape/dtype: {key}")
        conv = head.scaffold.patchify.conv
        if (head.patch_size != p or head.scaffold.patch_size != p or head.scaffold.patchify.patch_size != p
                or conv.kernel_size != (p, p) or conv.stride != (p, p)):
            raise RuntimeError(f"Head {i + 1} patch geometry and convolution must use PS{p}")
        resize.add(key)
    adapted, changes = dict(weights), []
    for key, value in weights.items():
        if key not in resize:
            if value.shape != current[key].shape or value.dtype != current[key].dtype:
                raise RuntimeError(f"Unapproved non-patch NN change: {key}")
            continue
        new = F.interpolate(value, size=(p, p), mode="bicubic", align_corners=False,
                            antialias=True) * (float(source_size ** 2) / (p ** 2))
        adapted[key] = new
        changes.append({"key": key, "old_shape": list(value.shape), "new_shape": list(new.shape),
                        "old_sha256": hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest(),
                        "new_sha256": hashlib.sha256(new.contiguous().numpy().tobytes()).hexdigest()})
    if len(changes) != len(resize) or any(adapted[k] is not weights[k] for k in weights if k not in resize):
        raise RuntimeError("Patch warmstart modified an unapproved state tensor")
    model.load_state_dict(adapted, strict=True)
    return changes


class FullCheckpointIO(TorchCheckpointIO):
    def __init__(self, workspace):
        super().__init__()
        self.root = (Path(workspace).resolve() / "checkpoints")

    def _path(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise RuntimeError("Resume checkpoint must belong to this workspace/checkpoints")
        return path

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        path = self._path(path)
        super().save_checkpoint(checkpoint, str(path), storage_options=storage_options)
        proof = path.with_suffix(path.suffix + ".sha256")
        temporary = proof.with_name(proof.name + ".tmp")
        temporary.write_text(file_sha256(path) + "\n")
        temporary.replace(proof)

    def load_checkpoint(self, path, map_location=None, **kwargs):
        if kwargs.get("weights_only") is True:
            raise RuntimeError("Full-state resume cannot use weights_only=True")
        path = self._path(path)
        return _read_checkpoint(path, map_location=map_location)


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_checkpoint(path, *, expected=None, map_location="cpu"):
    """Check the sidecar before deserialization and reject files changed during loading."""
    before = _file_identity(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    digest = sidecar.read_text().strip()
    if len(digest) != 64 or (expected is not None and expected != digest) or file_sha256(path) != digest:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False, mmap=expected is not None)
    if before != _file_identity(path) or sidecar.read_text().strip() != digest:
        raise RuntimeError("Checkpoint changed during loading")
    if (checkpoint.get("production_version") != VERSION or not checkpoint.get("loops")
            or not checkpoint.get("rank_rng") or len(checkpoint.get("lr_schedulers", [])) != 1
            or len(checkpoint.get("optimizer_states", [])) != 1):
        raise RuntimeError("Expected a complete AIR training checkpoint")
    return checkpoint


def _parent_checkpoint(model, config, active, datasets):
    """Validate the local parent and restrict the changes allowed at each phase boundary."""
    from train.quantization.checkpoint import CODEC_PREFIX, _groups, _check_adam, _check_nn_state

    init = config["initialization"]
    path = Path(init["checkpoint"])
    checkpoint = _read_checkpoint(path, expected=init["sha256"])
    identity = checkpoint["training_identity"]
    parent = identity["config"]
    old, new = parent["training"], config["training"]
    full = init["mode"] == "full_state_fork"
    adapt = init.get("policy") == ADAPTATION_POLICY
    step = init["parent_step"]
    epoch, remainder = divmod(step, old["steps_per_epoch"])
    meta = checkpoint["training_run"]
    world = old["num_nodes"] * old["devices"]
    if (any(identity[key] != active[key] for key in
            ("version", "sources", "native", "torch", "cuda", "lightning", "python", "cxx11_abi"))
            or checkpoint.get("pytorch-lightning_version") != active["lightning"]
            or identity["world_size"] != world or identity["recipe"]["datasets"] != datasets
            or parent["train_data"] != config["train_data"]
            or parent["valid_data"]["readable_index_sha256"] != config["valid_data"]["readable_index_sha256"]
            or parent["confidence_loss"] != config["confidence_loss"] or parent["stage_starts"] != config["stage_starts"]):
        raise RuntimeError("Parent sources, libraries, data or training recipe differ from this run")
    if (remainder or not old["start_step"] < step <= old["end_step"] or checkpoint["global_step"] != step
            or checkpoint["epoch"] != epoch - 1 or checkpoint["next_data_epoch"] != epoch
            or checkpoint["active_stage"] != 3 or meta.get("validation_origin") != "current_run"
            or meta.get("last_validated_step") != step or meta.get("validation_count") != config["valid_data"]["max_valid_num"]
            or checkpoint["loops"]["fit_loop"]["epoch_progress"]["current"]["processed"] != epoch):
        raise RuntimeError("Expected all four heads and a complete validation at the configured parent step")

    expected_model = copy.deepcopy(config["model"])
    expected_model.pop("quantization_bits", None)
    expected_model["quantize"] = False
    expected_model["init_pretrained"] = full
    if adapt:
        expected_model["gaussian_head_config"]["scaffold"]["patch_size"] = 7
    if checkpoint["model_config"] != parent["model"] or parent["model"] != expected_model:
        raise RuntimeError("Unexpected change to the parent model architecture")
    ancestry = parent["initialization"]
    proof = meta.get("initialization")
    if full:
        if (old["mode"] != "soft" or old["stage_policy"] != "progressive" or ancestry["mode"] != "none"
                or proof is not None or parent["optimizer"] != config["optimizer"]
                or parent["lr_scheduler"] != config["lr_scheduler"] or world != active["world_size"]
                or any(old[k] != new[k] for k in ("steps_per_epoch", "precision", "seed", "accumulate_grad_batches"))):
            raise RuntimeError("Phase 2 requires a matching Phase 1 optimizer, schedule, clock and rank topology")
    else:
        ps5 = expected_model["gaussian_head_config"]["scaffold"]["patch_size"] == 5
        if (old["mode"] != "soft_hard" or old["stage_policy"] != "all" or old["selection"] != new["selection"]
                or old["hard_weight"] != new["hard_weight"] or not isinstance(proof, dict)
                or proof.get("checkpoint_sha256") != ancestry.get("sha256")
                or proof.get("parent_global_step") != ancestry.get("parent_step")):
            raise RuntimeError("Adaptation and quantization require a verified Soft+Hard parent")
        if ps5:
            changes = proof.get("changed_kernels", [])
            if (ancestry.get("policy") != ADAPTATION_POLICY or proof.get("policy") != ADAPTATION_POLICY
                    or proof.get("original_full_state_validated") is not True
                    or proof.get("optimizer_scheduler_loops_rng_restored") is not False
                    or len(changes) != 4 or canonical(changes) != proof.get("kernel_adaptation_sha256")
                    or {c["key"] for c in changes} != {f"gaussian_heads.{i}.scaffold.patchify.conv.weight" for i in range(4)}
                    or any(c["old_shape"] != [64, 32, 7, 7] or c["new_shape"] != [64, 32, 5, 5] for c in changes)):
                raise RuntimeError("PS5 parent lacks a valid PS7 kernel adaptation record")
        elif (ancestry["mode"] != "full_state_fork" or proof.get("optimizer_scheduler_loops_payload_preserved") is not True
              or proof.get("rng_source_ranks") != list(range(world))):
            raise RuntimeError("PS7 parent lacks a complete Phase 2 continuation record")

    rng = checkpoint["rank_rng"]
    keys = {"python", "numpy", "torch", "cuda", "rank", "train_generator", "val_generator", "next_data_epoch"}
    if (len(rng) != world or any(set(row) != keys or row["rank"] != i or row["next_data_epoch"] != epoch
            or any(not isinstance(row[k], torch.Tensor) for k in ("torch", "cuda", "train_generator", "val_generator"))
            for i, row in enumerate(rng))):
        raise RuntimeError("Parent must contain every rank's RNG and data-generator state")
    weights = checkpoint["state_dict"]
    current = {"model." + k: v for k, v in model.state_dict().items() if not k.startswith(CODEC_PREFIX)}
    if not adapt:
        _check_nn_state(weights, current)
    # For adaptation the parent Adam moments use the original 7x7 tensor shapes.
    names = [name for name, _ in model.named_parameters() if not name.startswith(CODEC_PREFIX)]
    named = {name: weights["model." + name] for name in names}
    if set(weights) != set(current) or [k[6:] for k in weights if k[6:] in named] != names:
        raise RuntimeError("Parent model keys or parameter order changed")
    optimizer, scheduler = checkpoint["optimizer_states"][0], checkpoint["lr_schedulers"][0]
    if (parent["optimizer"]["type"] != "AdamW" or scheduler.get("last_epoch") != epoch
            or [group["lr"] for group in optimizer["param_groups"]] != scheduler.get("_last_lr")):
        raise RuntimeError("Parent AdamW and scheduler clocks disagree")
    _check_adam(optimizer, _groups(names, parent["optimizer"]), named, step)
    return checkpoint


def initialize_model(model, config, datasets):
    """Start a new optimizer after verifying a complete local floating checkpoint."""
    init = config["initialization"]
    path = Path(init["checkpoint"])
    before = _file_identity(path)
    checkpoint = _parent_checkpoint(model, config, training_identity(config), datasets)
    weights = {key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()}
    if init["policy"] == QUANTIZATION_PARENT_POLICY:
        from train.quantization.checkpoint import initialize_quantization_weights
        proof = initialize_quantization_weights(model, config, weights)
    elif init["policy"] == ADAPTATION_POLICY:
        changes = resize_patchify_weights(weights, model)
        proof = {"mode": "nn_only", "policy": init["policy"], "checkpoint_sha256": init["sha256"],
                 "parent_global_step": checkpoint["global_step"], "original_full_state_validated": True,
                 "optimizer_scheduler_loops_rng_restored": False, "changed_kernels": changes,
                 "kernel_adaptation_sha256": canonical(changes)}
    else:
        raise RuntimeError("Unsupported parent policy")
    if before != _file_identity(path):
        raise RuntimeError("Parent checkpoint changed while copying model weights")
    return proof


class Phase2CheckpointIO(FullCheckpointIO):
    """One full-state continuation from a completed Phase 1 checkpoint."""
    def __init__(self, workspace, module):
        super().__init__(workspace)
        self.module = module
        self.loaded_parent = False

    def load_checkpoint(self, path, map_location=None, **kwargs):
        config = self.module.config
        init = config["initialization"]
        if (kwargs.get("weights_only") is True or self.loaded_parent or any(self.root.glob("*.ckpt"))
                or init["mode"] != "full_state_fork" or Path(path).resolve() != Path(init["checkpoint"]).resolve()):
            raise RuntimeError("Phase 2 can fork once, before any local checkpoints exist")
        active = self.module._checkpoint_identity()
        parent = _parent_checkpoint(self.module.model, config, active, self.module._data_identity)
        proof = {"mode": init["mode"], "checkpoint_sha256": init["sha256"],
                 "parent_identity_sha256": canonical(parent["training_identity"]),
                 "parent_global_step": parent["global_step"], "rng_source_ranks": list(range(active["world_size"])),
                 "optimizer_scheduler_loops_payload_preserved": True}
        # Only the run metadata changes. Lightning restores all training state from the parent.
        view = dict(parent, training_identity=active, model_config=config["model"],
                    training_run=dict(parent["training_run"], initialization=proof,
                                      validation_origin="parent_original_manifest"))
        self.loaded_parent = True
        self.module._verified_phase2_view = view
        self.module._record("startup", {"event": "parent_fullstate_verified", **proof}, all_ranks=True)
        return view
