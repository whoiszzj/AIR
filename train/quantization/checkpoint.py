"""Initialize the codec and verify quantization optimizer state on resume."""
import fnmatch
import json
from pathlib import Path

import torch

from train.configuration import canonical


CODEC_PREFIX = "gaussian_codec."


def _groups(names, config):
    groups = []
    for group in config["params"]:
        rule = group["params"]
        groups.append([name for name in names
                       if any(fnmatch.fnmatch(name, pattern) for pattern in rule["include"])
                       and not any(fnmatch.fnmatch(name, pattern) for pattern in rule.get("exclude", []))])
    flattened = [name for group in groups for name in group]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(names):
        raise RuntimeError("Optimizer rules must cover each parameter exactly once")
    return groups


def shared_parameter_names(named):
    shared = tuple(sorted(name for name in named if name.startswith(CODEC_PREFIX)
                          and name.rsplit(".", 1)[-1] in {"raw_scale", "beta"}))
    if len(shared) != 8 or sum(named[name].numel() for name in shared) != 16:
        raise RuntimeError("Staged quantization requires two shared values for each of the eight channels")
    return shared


def shared_range_sha256(state):
    values = {}
    for name in shared_parameter_names(state):
        tensor = state[name].detach().cpu().contiguous()
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise RuntimeError("Non-finite or non-FP32 locked shared range")
        values[name] = tensor.numpy().tobytes().hex()
    return canonical(values)


def _check_adam(optimizer, layout, named, step, *, shared_only_steps=None):
    groups, state = optimizer.get("param_groups", []), optimizer.get("state", {})
    if ([len(group["params"]) for group in groups] != [len(names) for names in layout]
            or [len(names) for names in layout[:2]] != [412, 700]):
        raise RuntimeError("Original AdamW group sizes or codec group size changed")
    ids = [pid for group in groups for pid in group["params"]]
    shared = set(shared_parameter_names(named)) if shared_only_steps is not None else set()
    limits = {name: (step if shared_only_steps is None else shared_only_steps if name in shared
                     else step - shared_only_steps) for name in named}
    expected = {pid for group, names in zip(groups, layout, strict=True)
                for pid, name in zip(group["params"], names, strict=True) if limits[name] > 0}
    if (any(type(pid) is not int or pid < 0 for pid in ids) or len(set(ids)) != len(ids)
            or not isinstance(state, dict) or set(state) != expected):
        raise RuntimeError("Missing, duplicate or inactive AdamW states")
    for names, group in zip(layout, groups):
        for name, pid in zip(names, group["params"]):
            if not limits[name]:
                continue
            slot = state[pid]
            moments = {"exp_avg", "exp_avg_sq"} | ({"max_exp_avg_sq"} if group.get("amsgrad") else set())
            clock = slot.get("step")
            if (set(slot) != moments | {"step"} or not isinstance(clock, torch.Tensor)
                    or clock.numel() != 1 or not 0 < clock.item() <= limits[name]
                    or (name in shared and clock.item() != shared_only_steps)
                    or any(not isinstance(slot[field], torch.Tensor) or slot[field].shape != named[name].shape
                           or slot[field].dtype != named[name].dtype for field in moments)):
                raise RuntimeError(f"Incomplete or mismatched AdamW moments/clock: {name}")


def _check_nn_state(weights, current):
    if not isinstance(weights, dict) or set(weights) != set(current):
        raise RuntimeError("Checkpoint NN state-key mismatch")
    for key, value in weights.items():
        if not isinstance(value, torch.Tensor) or value.shape != current[key].shape or value.dtype != current[key].dtype:
            raise RuntimeError(f"NN shape/dtype changed: {key}")


def _quantization_layout(named, config):
    layout = _groups(named, config["optimizer"])
    if (len(layout) != 3 or [len(group) for group in layout[:2]] != [412, 700]
            or not layout[2] or set(layout[2]) != {name for name in named if name.startswith(CODEC_PREFIX)}):
        raise RuntimeError("Expected two floating AdamW groups followed by one codec-only group")
    return layout


def _initialization_proof(spec, model, layout):
    return {"mode": "nn_only", "policy": spec["policy"], "checkpoint_sha256": spec["sha256"],
            "parent_global_step": spec["parent_step"],
            "original_full_state_validated": True, "optimizer_scheduler_loops_rng_restored": False,
            "optimizer_parameter_names_sha256": canonical(layout),
            "new_codec_state_keys": sorted(key for key in model.state_dict() if key.startswith(CODEC_PREFIX))}


def initialize_quantization_weights(model, config, weights):
    """Copy the verified floating NN and keep the new codec for step-zero calibration."""
    layout = _quantization_layout(dict(model.named_parameters()), config)
    codec = {key: value for key, value in model.state_dict().items() if key.startswith(CODEC_PREFIX)}
    if not codec:
        raise RuntimeError("Quantization warmstart requires the new codec")
    model.load_state_dict({**weights, **codec}, strict=True)
    return _initialization_proof(config["initialization"], model, layout)


def staged_quantization_state(checkpoint, module, *, named=None, layout=None):
    boundary = module.config["quantization"]["shared_only_steps"]
    step = checkpoint["global_step"]
    if not 0 < step <= module.training_config["end_step"] or step % module.total_num_steps:
        raise RuntimeError("Staged quantized checkpoint is outside a completed epoch boundary")
    if named is None:
        named = dict(module.model.named_parameters())
        layout = _quantization_layout(named, module.config)
    _check_adam(checkpoint["optimizer_states"][0], layout, named, step, shared_only_steps=min(step, boundary))
    weights = {key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()
               if key.startswith("model." + CODEC_PREFIX)}
    if step <= boundary and any(torch.count_nonzero(value) for key, value in weights.items() if ".offset_net." in key):
        raise RuntimeError("Offset weights must remain zero at the shared-only checkpoint")
    return {"shared_only_steps": boundary, "completed_mode": "shared_only" if step <= boundary else "offset_only",
            "shared_lock_sha256": shared_range_sha256(weights) if step >= boundary else None}


def validate_quantized_resume(checkpoint, spec, module):
    """Verify this run's own AdamW, StepLR and calibration, not the parent's."""
    meta = checkpoint["training_run"]
    optimizer, scheduler = checkpoint["optimizer_states"][0], checkpoint["lr_schedulers"][0]
    named = dict(module.model.named_parameters())
    layout = _quantization_layout(named, module.config)
    step = checkpoint["global_step"]
    epochs = step // module.total_num_steps
    rates = [group["lr"] for group in module.config["optimizer"]["params"]]
    schedule = module.config["lr_scheduler"]["params"]
    expected_rates = rates.copy()
    for _ in range(epochs // schedule["step_size"]):
        expected_rates = [rate * schedule["gamma"] for rate in expected_rates]
    if (meta.get("initialization") != _initialization_proof(spec, module.model, layout)
            or checkpoint.get("model_config") != module.config["model"]
            or scheduler.get("step_size") != schedule["step_size"] or scheduler.get("gamma") != schedule["gamma"]
            or scheduler.get("base_lrs") != rates or scheduler.get("last_epoch") != epochs
            or scheduler.get("_last_lr") != expected_rates
            or [group.get("initial_lr") for group in optimizer["param_groups"]] != rates
            or [group["lr"] for group in optimizer["param_groups"]] != expected_rates):
        raise RuntimeError("Own quantized checkpoint has different NN ancestry or local AdamW/StepLR state")
    _check_nn_state(checkpoint["state_dict"], module.state_dict())
    if "shared_only_steps" in module.config["quantization"]:
        stage = staged_quantization_state(checkpoint, module, named=named, layout=layout)
        if meta.get("quantization_stage") != stage:
            raise RuntimeError("Own quantized checkpoint changed its stage or locked shared range")
        module._shared_lock_sha256 = stage["shared_lock_sha256"]
    else:
        _check_adam(optimizer, layout, named, step)
    calibration = meta.get("quantization_calibration")
    path = Path(module.workspace) / "quantization" / "calibration.json"
    if (not isinstance(calibration, dict) or path.parent.is_symlink() or path.is_symlink()
            or not path.is_file() or json.loads(path.read_text()) != calibration):
        raise RuntimeError("Own quantized checkpoint must retain its original physical calibration proof")
    # on_train_start checks its full manifest and identity after Lightning restores all states.
    module._quantization_calibration_proof = calibration
