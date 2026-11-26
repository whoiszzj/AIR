"""Metadata-only contracts for the supported FP32, fixed-16x16 CUDA path.

No casts, transfers or tensor-value scans here. Native entrypoints repeat the
safety checks, including the finite/nonnegative depth policy before key packing.
"""
import operator

import torch


_INT32_MAX = (1 << 31) - 1


def _positive_int(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not 0 < value <= _INT32_MAX:
        raise ValueError(f"{name} must be positive and fit in int32")
    return value


def _image_size(height, width):
    height = _positive_int(height, "img_height")
    width = _positive_int(width, "img_width")
    if height * width > _INT32_MAX:
        raise ValueError("Image pixel count must fit the CUDA int32 index")
    return height, width


def _tile_bounds(value, height, width):
    try:
        bounds = tuple(value)
    except TypeError as exc:
        raise TypeError("tile_bounds must contain three integers") from exc
    if len(bounds) != 3:
        raise ValueError("tile_bounds must contain three integers")
    bounds = tuple(_positive_int(v, f"tile_bounds[{i}]") for i, v in enumerate(bounds))
    expected = ((width + 15) // 16, (height + 15) // 16, 1)
    if bounds != expected:
        raise ValueError(f"tile_bounds must match the fixed 16x16 image grid: expected {expected}, got {bounds}")


def _tensor(tensor, name, shapes, dtype, device=None):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape) not in shapes:
        raise ValueError(f"{name} must have shape in {shapes}, got {tuple(tensor.shape)}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")


def _point_count(tensor, name, columns):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 2 or tensor.shape[1] != columns:
        raise ValueError(f"{name} must have shape (N, {columns}), got {tuple(tensor.shape)}")
    count = tensor.shape[0]
    if not 0 < count <= _INT32_MAX:
        raise ValueError("This renderer requires N > 0 fitting int32; empty point sets are not supported")
    return count


def validate_projection(means, scales, rotation, height, width, tile_bounds):
    """Reject unsupported batching/layout before the custom Function/native call."""
    height, width = _image_size(height, width)
    _tile_bounds(tile_bounds, height, width)
    count = _point_count(means, "means2d", 2)
    _tensor(means, "means2d", ((count, 2),), torch.float32)
    _tensor(scales, "scales2d", ((count, 2),), torch.float32, means.device)
    _tensor(rotation, "rotation", ((count, 1),), torch.float32, means.device)


def validate_raster(xys, depths, radii, conics, tile_hits, colors, opacity,
                    height, width, block_h, block_w, background=None):
    """Check supported public inputs; opacity values/semantics are unchanged."""
    height, width = _image_size(height, width)
    block_h = _positive_int(block_h, "BLOCK_H")
    block_w = _positive_int(block_w, "BLOCK_W")
    if (block_h, block_w) != (16, 16):
        raise ValueError("Only BLOCK_H=16 and BLOCK_W=16 are supported by the compiled kernels")
    count = _point_count(xys, "xys", 2)
    device = xys.device
    _tensor(xys, "xys", ((count, 2),), torch.float32)
    vector_shapes = ((count,), (count, 1))
    _tensor(depths, "depths", vector_shapes, torch.float32, device)
    _tensor(radii, "radii", vector_shapes, torch.int32, device)
    _tensor(conics, "conics", ((count, 3),), torch.float32, device)
    _tensor(tile_hits, "num_tiles_hit", vector_shapes, torch.int32, device)
    _tensor(colors, "colors", ((count, 3),), torch.float32, device)
    # Native backward returns (N,1); do not silently accept a flat opacity input.
    _tensor(opacity, "opacity", ((count, 1),), torch.float32, device)
    if background is not None:
        _tensor(background, "background", ((3,),), torch.float32, device)
