"""Resolve training configurations without importing Torch or touching images."""
import copy
import hashlib
import json
import math
from pathlib import Path


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(base, update):
    # On changing component type, do not inherit parameters of the old type.
    if "type" in base and "type" in update and base["type"] != update["type"]:
        return copy.deepcopy(update)
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = (merge(result[key], value) if isinstance(value, dict)
                       and isinstance(result.get(key), dict) else copy.deepcopy(value))
    return result


def load_config(path, seen=()):
    path = Path(path).resolve(strict=True)
    if path in seen:
        raise ValueError("configuration inheritance cycle")
    value = json.loads(path.read_text())
    parent = value.pop("extends", None)
    inherited = load_config(path.parent / parent, (*seen, path)) if parent else {}
    return merge(inherited, value)


ADAPTATION_POLICY = "ps7_to_ps5_bicubic_antialias_area_v1"
QUANTIZATION_PARENT_POLICY = "quantization_warmstart_v1"


def validate_quantization_config(config, spec):
    """Require a verified floating NN and a fresh, independently configured recipe."""
    q, t, model = config["quantization"], config["training"], config["model"]
    world = t["num_nodes"] * t["devices"]
    if (spec.get("mode") != "nn_only" or spec.get("policy") != QUANTIZATION_PARENT_POLICY
            or model.get("head_num") != 4 or model.get("init_pretrained") is not False
            or t["mode"] != "soft_hard" or t["stage_policy"] != "all" or t["precision"] != "32-true"
            or t.get("num_sanity_val_steps", 0) != 0 or t["start_step"] != 0 or t["loss_step_offset"] != 0):
        raise ValueError("Quantization needs a floating four-head parent and a fresh FP32 Soft+Hard run")

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    widths = model.get("quantization_bits", {})
    channels = {"xy": 2, "scaling": 2, "rotation": 1, "YCrCb": 3}
    cal, loss = q.get("calibration", {}), q.get("loss", {})
    staged = "shared_only_steps" in q
    if staged and (type(q["shared_only_steps"]) is not int
                   or not 0 < q["shared_only_steps"] < t["end_step"]
                   or q["shared_only_steps"] % t["steps_per_epoch"]
                   or model["gaussian_head_config"]["scaffold"]["patch_size"] != 5
                   or "reuse" in cal):
        raise ValueError("Staged PS5 quantization needs fresh calibration and a shared-only epoch boundary")
    if "reuse" in cal:
        reuse = cal["reuse"]
        if (not isinstance(reuse, dict) or set(reuse) != {"path", "file_sha256"}
                or not isinstance(reuse["path"], str) or not Path(reuse["path"]).is_absolute()
                or not isinstance(reuse["file_sha256"], str) or len(reuse["file_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in reuse["file_sha256"])):
            raise ValueError("Calibration reuse requires an absolute source proof and pinned file SHA256")
    opt, schedule = config["optimizer"], config["lr_scheduler"]
    groups, params = opt.get("params", []), schedule.get("params", {})
    keys = {"target", "loss", "calibration"} | ({"shared_only_steps"} if staged else set())
    if (set(q) != keys or q["target"] != "pruned_hard_raw"
            or set(widths) != set(channels) or any(not isinstance(widths[key], list) or len(widths[key]) != count
               or any(type(b) is not int or not 1 <= b <= 16 for b in widths[key]) for key, count in channels.items())
            or type(cal.get("sample_count")) is not int or cal["sample_count"] <= 0 or cal["sample_count"] % world
            or type(cal.get("seed")) is not int or type(cal.get("num_workers")) is not int or cal["num_workers"] < 0
            or cal.get("source") != "training_pool" or cal.get("replacement") is not False or cal.get("statistic") != "minmax"
            or set(loss) != {"rgb", "parameters"}
            or not all(positive(loss[key]) for key in ("rgb", "parameters"))
            or opt.get("type") != "AdamW" or len(groups) != 3 or not all(positive(group.get("lr")) for group in groups)
            or schedule.get("type") != "StepLR" or set(params) != {"step_size", "gamma"}
            or type(params["step_size"]) is not int or params["step_size"] < 1
            or not positive(params["gamma"]) or params["gamma"] > 1):
        raise ValueError("Invalid post-pruning codec, calibration, loss or fresh AdamW/StepLR recipe")


def resolve_config(path, overrides=None, *, init_from=None):
    config = load_config(path)
    init = config.setdefault("initialization", {"mode": "none"})
    if init_from is not None:
        if init["mode"] == "none":
            raise ValueError("--init-from is only for a new phase with a parent checkpoint")
        init["checkpoint"] = str(Path(init_from).absolute())
    mode = init.get("mode", "none")
    if mode not in ("none", "nn_only", "full_state_fork"):
        raise ValueError("Unsupported initialization mode")

    t = config.setdefault("training", {})
    defaults = dict(mode="soft", stage_policy="progressive", start_step=0, end_step=120000,
                    steps_per_epoch=10000, batch_size=5, accumulate_grad_batches=1,
                    num_nodes=1, devices=1, precision="32-true", seed=114514,
                    gradient_checkpointing=True, log_every=20, vis_every=2000,
                    tensorboard=True, loss_step_offset=0)
    for key, value in defaults.items():
        t.setdefault(key, value)
    overrides = {key: value for key, value in (overrides or {}).items() if value is not None}
    max_epochs, patch = overrides.pop("max_epochs", None), overrides.pop("patch_size", None)
    t.update(overrides)
    for key in ("steps_per_epoch", "batch_size", "accumulate_grad_batches", "num_nodes", "devices", "log_every"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    steps = t["steps_per_epoch"]
    if max_epochs is not None:
        t["end_step"] = max_epochs * steps
    start = t["start_step"]
    if (type(start) is not int or start < 0 or start % steps or type(t["end_step"]) is not int
            or t["end_step"] <= start or t["end_step"] % steps):
        raise ValueError("Start and end must be increasing complete logical epoch boundaries")
    quantization = config.get("quantization")
    model = config["model"]
    enabled = model.get("quantize", False)
    if (type(enabled) is not bool or enabled != isinstance(quantization, dict)
            or (not enabled and ("quantization" in config or "quantization_bits" in model
                                 or init.get("policy") == QUANTIZATION_PARENT_POLICY))):
        raise ValueError("Codec and explicit NN-only quantization recipe must agree")
    if not all(config[k].get("require_readable_index") is True for k in ("train_data", "valid_data")):
        raise ValueError("Both datasets must use verified image indices")
    valid_count = config["valid_data"]["max_valid_num"]
    if type(valid_count) is not int or valid_count <= 0 or valid_count % (t["num_nodes"] * t["devices"]):
        raise ValueError("Validation count must be positive and divisible by the number of ranks")
    if mode != "none" and (type(init.get("parent_step")) is not int or init["parent_step"] <= 0):
        raise ValueError("A new phase requires an explicit positive parent_step")
    if mode == "full_state_fork":
        if (start != init["parent_step"] or t["mode"] != "soft_hard" or t["stage_policy"] != "all"
                or model["init_pretrained"] or enabled):
            raise ValueError("Phase 2 must continue the floating Phase 1 clock with all heads active")
    elif start != 0:
        raise ValueError("Nonzero start requires a verified full-state fork")
    if mode == "nn_only" and not enabled:
        if (init.get("policy") != ADAPTATION_POLICY or t["mode"] != "soft_hard" or model["init_pretrained"]
                or t["loss_step_offset"] != init["parent_step"]):
            raise ValueError("PS5 adaptation needs a mature PS7 parent and its loss clock")
    if t["mode"] not in ("soft", "soft_hard") or t["stage_policy"] not in ("progressive", "all"):
        raise ValueError("invalid training mode or stage policy")
    if t["mode"] == "soft_hard" and t["stage_policy"] != "all":
        raise ValueError("soft/hard finetuning requires all mature heads")

    if model.get("head_num") != 4:
        raise ValueError("AIR training requires four stage predictors")
    if set(model) - {"head_num", "quantize", "quantization_bits", "init_pretrained",
                     "gaussian_head_config", "router_config"}:
        raise ValueError("Unsupported AIR model option")
    if patch is not None:
        if type(patch) is not int or patch < 1:
            raise ValueError("patch_size must be a positive integer")
        head = model["gaussian_head_config"]
        head["scaffold" if "scaffold" in head else "patch_embedding"]["patch_size"] = patch
    size = model["gaussian_head_config"]["scaffold"]["patch_size"]
    if type(size) is not int or size not in (5, 7) or (not enabled and size != (5 if mode == "nn_only" else 7)):
        raise ValueError("Use PS7 for pretraining and fine-tuning, PS5 for adaptation")
    selection = t.get("selection", {})
    if selection.get("kind", "confidence") != "confidence":
        raise ValueError("Hard selection supports only confidence thresholds")
    draw = selection.get("sample", {})
    lower, upper, val = draw.get("lower", 0.0), draw.get("upper", 0.5), selection.get("eval_threshold", 0.5)
    if (any(type(v) not in (int, float) for v in (lower, upper, val))
            or not 0 <= lower < upper <= 1 or not 0 <= val <= 1 or set(draw) - {"lower", "upper"}):
        raise ValueError("Invalid training/evaluation confidence threshold settings")
    if enabled:
        validate_quantization_config(config, init)
    return config
