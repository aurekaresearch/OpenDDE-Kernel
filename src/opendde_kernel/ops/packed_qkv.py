"""Q/K/V storage reuse while preserving each public Linear's GEMM geometry."""


def pack_qkv_weights(q_weight, k_weight, v_weight, *, dtype=None):
    """Build one caller-scoped packed weight; no global lifetime/cache."""
    import torch

    packed = torch.cat((q_weight, k_weight, v_weight), dim=0)
    return packed if dtype is None else packed.to(dtype=dtype)


def packed_qkv_projection(
    query_input, q_weight, k_weight, v_weight, *, packed_weight=None
):
    """Project Q/K/V with shared input conversion and three original GEMMs.

    Weight packing is intentionally local and inference-oriented in this first
    implementation. A wider concatenated GEMM is not bitwise equivalent across
    all geometries, including full and short chunks. Preserve the public GEMM
    and output layouts; reuse conversion storage, never the reduction tree.
    """
    import torch
    import torch.nn.functional as F

    widths = (q_weight.shape[0], k_weight.shape[0], v_weight.shape[0])
    if not (q_weight.ndim == k_weight.ndim == v_weight.ndim == 2):
        raise ValueError("Q/K/V weights must be matrices")
    if not (
        q_weight.shape[1] == k_weight.shape[1] == v_weight.shape[1]
        == query_input.shape[-1]
    ):
        raise ValueError("Q/K/V input widths must match")
    if packed_weight is not None and packed_weight.shape != (sum(widths), query_input.shape[-1]):
        raise ValueError("packed QKV weight has an incompatible shape")
    weights = (q_weight, k_weight, v_weight)
    if packed_weight is not None:
        weights = packed_weight.split(widths, dim=0)
    if torch.is_grad_enabled():
        # Training uses the independent-edge factory in the caller. Do not
        # silently introduce one shared differentiable cast here.
        if query_input.dtype is torch.bfloat16:
            with torch.autocast(device_type=query_input.device.type, enabled=False):
                return tuple(F.linear(query_input, w.to(dtype=torch.bfloat16)) for w in weights)
        return tuple(F.linear(query_input, w) for w in weights)

    effective_bf16 = query_input.dtype is torch.bfloat16 or (
        query_input.dtype is torch.float32
        and torch.is_autocast_enabled(query_input.device.type)
        and torch.get_autocast_dtype(query_input.device.type) is torch.bfloat16
    )
    if effective_bf16:
        with torch.autocast(device_type=query_input.device.type, enabled=False):
            converted = query_input.to(dtype=torch.bfloat16)
            return tuple(F.linear(converted, w.to(dtype=torch.bfloat16)) for w in weights)
    return tuple(F.linear(query_input, w) for w in weights)
