"""Opt-in e4m3 projections for the inference Triangle Attention (``LIFERNEL_FP8=1`` or ``LIFERNEL_FP8=triangle_attention``).

The packed ``q|k|v|gate`` projection of the normalised pair rows and the output projection of the gated attention value are the
two cuBLAS GEMMs of the inference Triangle Attention (3.9e12 FLOP per direction at N=1211, C=512: 27 ms of the 65 ms module on an
H20).  This module replaces them by ``torch._scaled_mm`` on e4m3 operands: the activation rows are quantised per row
(``s = rowmax|x| / 448``, one Triton pass), the weights once per output channel; fp32 accumulation, bf16 results, the stock
rounding points.  Numerics class "approx" (3-mantissa-bit operands) -- never selected unless requested, reported by name.

The FlashPairformer members read the ``[.., S, H, D]`` column views of the packed result in place (as the bf16 path does).
"""
from __future__ import annotations

import torch

from opendde_kernel import arch

STATS = {"qkvg_calls": 0, "output_calls": 0}
_WEIGHT_CACHE: dict = {}


def fp8_projection_supported(device) -> bool:
    prof = arch.profile(device)
    return prof is not None and prof.cc >= (8, 9) and hasattr(torch, "_scaled_mm")


def _quantized_weight(w: torch.Tensor):
    """``(w_q, s)``: ``w [N, K]`` per output row to e4m3 with fp32 scales, cached by identity/version."""
    key = (w.data_ptr(), tuple(w.shape), str(w.device), getattr(w, "_version", 0))
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None and hit[0]() is not None:
        return hit[1], hit[2]
    import weakref

    wf = w.detach().float()
    s = wf.abs().amax(dim=1).clamp_min(1e-12) / 448.0
    w_q = (wf / s[:, None]).to(torch.float8_e4m3fn).contiguous()
    if len(_WEIGHT_CACHE) > 256:
        _WEIGHT_CACHE.clear()
    _WEIGHT_CACHE[key] = (weakref.ref(w), w_q, s)
    return w_q, s


def scaled_linear_fp8(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight^T`` for bf16 rows ``x [.., K]`` on cuBLAS's e4m3 GEMM (per-row / per-channel scales), bf16 result."""
    from opendde_kernel.ops.row_layer_norm import quantize_rows_fp8

    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(1) != 1:
        rows = rows.contiguous()
    x_q, s_x = quantize_rows_fp8(rows)
    w_q, s_w = _quantized_weight(weight)
    out = torch._scaled_mm(x_q, w_q.t(), scale_a=s_x[:, None], scale_b=s_w[None, :], out_dtype=torch.bfloat16)
    return out.view(*x.shape[:-1], weight.shape[0])


def fp8_triangle_attention_hooks(weights, device) -> dict | None:
    """The ``triangle_attention_update_torch`` hooks of the fp8 member, or ``None`` when not requested / not supported."""
    if not arch.fp8_requested("triangle_attention") or not fp8_projection_supported(device):
        return None
    from opendde_kernel.api import _research_packed_qkvg_weight

    packed = _research_packed_qkvg_weight(weights)
    width = int(weights.q_weight.shape[0])
    gate_cache: list = [None]

    def qkvg_projection(query_input, _q_weight, _k_weight, _v_weight):
        STATS["qkvg_calls"] += 1
        projected = scaled_linear_fp8(query_input, packed)
        query, key, value, gate = projected.split((width,) * 4, dim=-1)
        gate_cache[0] = gate
        return query, key, value

    def gate(_query_input, _gate_weight, attention_output):
        g = gate_cache[0]
        gate_cache[0] = None
        if g is None:
            raise RuntimeError("fp8 QKVG projection did not populate the gate")
        from opendde_kernel.ops.diffusion_block_elementwise import gated

        return gated(attention_output.reshape(g.shape), g)

    def output_projection(update, output_weight):
        STATS["output_calls"] += 1
        return scaled_linear_fp8(update, output_weight)

    return {"_qkv_projection_impl": qkvg_projection, "_gated_linear_impl": gate, "_output_projection_impl": output_projection}
