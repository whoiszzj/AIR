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


VERSION = "confidence_v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_identity(config):
    root = Path(__file__).resolve().parents[1]
    sources = {str(path.relative_to(root)): file_sha256(path)
               for directory in (root / "model", root / "train", root / "utils") if directory.is_dir()
               for path in sorted(directory.rglob("*.py"))}
    extension = importlib.import_module("gsplat.csrc")
    backend = importlib.import_module("gsplat.cuda._backend")
    if backend._C is not extension:
        raise RuntimeError("gsplat must use the installed extension without runtime replacement")
    native = {}
    prefix = Path(sys.prefix).resolve()
    for name in ("gsplat.csrc", "fused_ssim_cuda"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve(strict=True)
        if not path.is_relative_to(prefix):
            raise RuntimeError(f"{name} must come from the active environment")
        native[name] = file_sha256(path)
    descriptor = Path(extension.__file__).with_name("_build_info.json")
    if not descriptor.is_file():
        raise RuntimeError("Install the approved gsplat build before training")
    info = json.loads(descriptor.read_text())
    if (info.get("kind") != "INSTANT_GI2_GSPLAT_INSTALL_V1"
            or info.get("torch_version") != torch.__version__
            or info.get("torch_cuda") != torch.version.cuda
            or info.get("extension_sha256") != native["gsplat.csrc"]):
        raise RuntimeError("Installed gsplat build identity or ABI mismatch")
    site = descriptor.parent.parent.resolve()
    if len(info.get("package_files", {})) != 658 or len(info.get("source_inventory", {})) != 657:
        raise RuntimeError("Incomplete gsplat package/source inventory")
    source_digest = hashlib.sha256(json.dumps(info["source_inventory"], sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
    if source_digest != "9d0092f54cd294f894f83200eebf74881c7fc819a314ad6ab83a23b8322c8fd1":
        raise RuntimeError("gsplat source inventory is not the approved renderer")
    for name, expected in info["package_files"].items():
        path = (site / name).resolve(strict=True)
        if not path.is_relative_to(site) or file_sha256(path) != expected:
            raise RuntimeError(f"Installed gsplat file changed: {name}")
    vendor = root / "submodules" / "gsplat"
    for name, expected in info["source_inventory"].items():
        if file_sha256(vendor / name) != expected:
            raise RuntimeError(f"gsplat vendor source changed: {name}")
    approved = {("2.6.0+cu118", "11.8"): "b82e5b69235b2568f21bdf8e397077f957e10b0cb470e50736f1e76087e2810c",
                ("2.10.0+cu126", "12.6"): "dc0c45f63422b7cfce773591d54d8fb57626040c8f60169eaf0d3878ab1a0183"}
    if approved.get((str(torch.__version__), torch.version.cuda)) != native["gsplat.csrc"]:
        raise RuntimeError("Native extension is not an approved build for this Torch/CUDA ABI")
    native["gsplat_build_info"] = file_sha256(descriptor)
    native["fused_ssim"] = file_sha256(importlib.import_module("fused_ssim").__file__)
    return {"version": VERSION, "config": config, "sources": sources, "native": native,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "lightning": importlib.metadata.version("pytorch-lightning"),
            "python": list(sys.version_info[:2]), "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "world_size": torch.distributed.get_world_size()
            if torch.distributed.is_initialized() else 1}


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
        before = path.stat()
        expected = path.with_suffix(path.suffix + ".sha256").read_text().strip()
        if len(expected) != 64 or file_sha256(path) != expected:
            raise RuntimeError("Checkpoint SHA256 mismatch")
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise RuntimeError("Checkpoint changed during loading")
        if (checkpoint.get("production_version") != VERSION
                or not checkpoint.get("optimizer_states")
                or not checkpoint.get("lr_schedulers")
                or not checkpoint.get("loops")
                or not checkpoint.get("rank_rng")):
            raise RuntimeError("Expected a complete confidence_v1 Lightning checkpoint")
        return checkpoint
