"""Optional public-cuDNN fused Triangle Attention backward adapter.

The adapter deliberately uses cuDNN Frontend's documented SDPA graph API.
It does not depend on cuEq's private extension.  The first implementation is
an explicit research route for dense BF16 local blocks: cuDNN computes
``dQ/dK/dV`` and the shared ``dBias`` in one execution plan, avoiding the
separate score materialization and bias reduction in OpenDDE-Kernel's analytical
derivative.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


def _chunk_outer_for_workspace(
    outer: int,
    workspace_bytes: int,
    max_workspace_bytes: int,
) -> int:
    """Choose a geometry-derived outer chunk for the requested scratch cap."""

    if max_workspace_bytes <= 0 or workspace_bytes <= max_workspace_bytes:
        return outer
    return max(
        1,
        int(outer * max_workspace_bytes / workspace_bytes * 0.9),
    )


def _dtype_name(dtype) -> str:
    import torch

    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    raise TypeError("cuDNN fused backward currently supports BF16/FP16 only")


def _cudnn_dtype(name: str):
    import cudnn

    return (
        cudnn.data_type.BFLOAT16
        if name == "bf16"
        else cudnn.data_type.HALF
    )


@dataclass
class _BackwardPlan:
    graph: object
    descriptors: tuple[object, ...]
    workspace_bytes: int


@lru_cache(maxsize=32)
def _build_backward_plan(
    device_index: int,
    dtype_name: str,
    q_shape: tuple[int, ...],
    q_stride: tuple[int, ...],
    k_shape: tuple[int, ...],
    k_stride: tuple[int, ...],
    output_stride: tuple[int, ...],
    stats_stride: tuple[int, ...],
    bias_shape: tuple[int, ...],
    bias_stride: tuple[int, ...],
    use_padding_mask: bool,
    scale: float,
) -> _BackwardPlan:
    import cudnn
    import torch

    with torch.cuda.device(device_index):
        graph = cudnn.pygraph(
            io_data_type=_cudnn_dtype(dtype_name),
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_version=torch.cuda.get_device_capability(device_index)[0] * 10
            + torch.cuda.get_device_capability(device_index)[1],
        )

        def tensor(name, shape, stride, data_type=None):
            return graph.tensor(
                name=name,
                dim=shape,
                stride=stride,
                data_type=data_type or _cudnn_dtype(dtype_name),
            )

        q = tensor("q", q_shape, q_stride)
        k = tensor("k", k_shape, k_stride)
        v = tensor("v", k_shape, k_stride)
        output = tensor("output", q_shape, output_stride)
        grad_output = tensor("grad_output", q_shape, output_stride)
        stats_shape = (*q_shape[:-1], 1)
        stats = tensor(
            "stats",
            stats_shape,
            stats_stride,
            cudnn.data_type.FLOAT,
        )
        bias = tensor("bias", bias_shape, bias_stride)
        bias_grad = tensor("bias_grad", bias_shape, bias_stride)
        sequence_shape = (q_shape[0], 1, 1, 1)
        sequence_stride = (1, 1, 1, 1)
        sequence_q = (
            tensor(
                "sequence_q",
                sequence_shape,
                sequence_stride,
                cudnn.data_type.INT32,
            )
            if use_padding_mask
            else None
        )
        sequence_kv = (
            tensor(
                "sequence_kv",
                sequence_shape,
                sequence_stride,
                cudnn.data_type.INT32,
            )
            if use_padding_mask
            else None
        )
        q_grad, k_grad, v_grad = graph.sdpa_backward(
            name="lifernel_cudnn_triangle_backward",
            q=q,
            k=k,
            v=v,
            o=output,
            dO=grad_output,
            stats=stats,
            attn_scale=scale,
            bias=bias,
            dBias=bias_grad,
            use_padding_mask=use_padding_mask,
            seq_len_q=sequence_q,
            seq_len_kv=sequence_kv,
            use_deterministic_algorithm=False,
        )
        q_grad.set_output(True).set_dim(q_shape).set_stride(q_stride)
        k_grad.set_output(True).set_dim(k_shape).set_stride(k_stride)
        v_grad.set_output(True).set_dim(k_shape).set_stride(k_stride)
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans(
            [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
        )
        graph.check_support()
        graph.build_plans()
        return _BackwardPlan(
            graph=graph,
            descriptors=(
                q,
                k,
                v,
                output,
                grad_output,
                stats,
                bias,
                q_grad,
                k_grad,
                v_grad,
                bias_grad,
                sequence_q,
                sequence_kv,
            ),
            workspace_bytes=int(graph.get_workspace_size()),
        )


def cudnn_attention_backward(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
    *,
    trusted_prefix_mask: bool = False,
):
    """Run fused dense local attention backward through public cuDNN.

    Inputs use ``[outer, heads, sequence, channels]``.  The triangle bias is
    shared over ``outer`` and therefore has shape ``[heads, query, key]``.
    Prefix-padding and rectangular Ring blocks are supported.  Public callers
    validate the prefix contract.  OpenDDE-Kernel's internal Ring/P1 integration may
    set ``trusted_prefix_mask`` because it constructs this mask itself; that
    avoids a GPU-to-CPU synchronization at every Pairformer block.
    """

    import torch

    try:
        import cudnn  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "cuDNN fused backward requires the optional cudnn Python frontend"
        ) from error
    if not query.is_cuda:
        raise RuntimeError("cuDNN fused backward requires CUDA tensors")
    dtype_name = _dtype_name(query.dtype)
    if not all(t.dtype == query.dtype for t in (key, value, bias)):
        raise TypeError("Q/K/V/bias must have the same dtype for SM80 cuDNN SDPA")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("cuDNN fused backward expects rank-four Q/K/V")
    if query.shape != output.shape or query.shape != grad_output.shape:
        raise ValueError("Q/output/dOutput shapes must match")
    if key.shape != value.shape or query.shape[:2] != key.shape[:2]:
        raise ValueError("incompatible Q/K/V shapes")
    expected_bias = (query.shape[1], query.shape[2], key.shape[2])
    if tuple(bias.shape) != expected_bias:
        raise ValueError(f"expected shared bias shape {expected_bias}")
    bool_mask = mask.to(dtype=torch.bool)
    if bool_mask.shape != (query.shape[0], key.shape[2]):
        raise ValueError("mask must be [outer,key]")
    lengths = bool_mask.sum(dim=-1, dtype=torch.int32)
    if trusted_prefix_mask:
        # A full mask is represented by a prefix length equal to K, so the
        # internal path can use one graph family without a host synchronization.
        use_padding_mask = True
    else:
        use_padding_mask = not bool(bool_mask.all())
    if use_padding_mask:
        expected = (
            torch.arange(key.shape[2], device=mask.device)[None, :]
            < lengths[:, None]
        )
        if not trusted_prefix_mask and not bool(torch.equal(bool_mask, expected)):
            raise ValueError("cuDNN fused backward requires prefix-aligned masks")
        sequence_q = torch.full(
            (query.shape[0], 1, 1, 1),
            query.shape[2],
            device=query.device,
            dtype=torch.int32,
        )
        sequence_kv = lengths.reshape(-1, 1, 1, 1).contiguous()
    else:
        sequence_q = None
        sequence_kv = None

    # BioIR stores canonical BSHD tensors and exposes BHSD through a stride
    # view.  The SM80 public cuDNN plan accepts that view but selects a much
    # slower execution family.  cuEq normalizes the same boundary.  Do it
    # explicitly here so the fused kernel, rather than an incidental layout,
    # is what this research route measures.
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    output = output.contiguous()
    grad_output = grad_output.contiguous()
    stats = lse.unsqueeze(-1) if lse.ndim == 3 else lse
    stats = stats.contiguous()
    if stats.shape != (*query.shape[:-1], 1):
        raise ValueError("LSE must be [outer,heads,query] or have a trailing one")
    bias4 = bias.unsqueeze(0).contiguous()
    device_index = query.device.index
    plan = _build_backward_plan(
        int(device_index),
        dtype_name,
        tuple(query.shape),
        tuple(query.stride()),
        tuple(key.shape),
        tuple(key.stride()),
        tuple(output.stride()),
        tuple(stats.stride()),
        tuple(bias4.shape),
        tuple(bias4.stride()),
        use_padding_mask,
        float(scale),
    )
    max_workspace_bytes = int(
        os.environ.get("LIFERNEL_CUDNN_MAX_WORKSPACE_BYTES", "0")
    )
    if (
        max_workspace_bytes > 0
        and plan.workspace_bytes > max_workspace_bytes
        and query.shape[0] > 1
    ):
        # The leading outer dimension consists of independent attention
        # problems. Bound scratch without changing Q/K/V ownership: each
        # chunk writes disjoint dQ/dK/dV slices, while only the shared dBias
        # needs an ordered FP32 merge. The headroom accommodates plan
        # workspace quantization; recursion handles a remaining overshoot.
        chunk_outer = _chunk_outer_for_workspace(
            query.shape[0],
            plan.workspace_bytes,
            max_workspace_bytes,
        )
        query_grad = torch.empty_like(query)
        key_grad = torch.empty_like(key)
        value_grad = torch.empty_like(value)
        bias_grad = torch.zeros_like(bias, dtype=torch.float32)
        for begin in range(0, query.shape[0], chunk_outer):
            end = min(begin + chunk_outer, query.shape[0])
            chunk_grads = cudnn_attention_backward(
                query[begin:end],
                key[begin:end],
                value[begin:end],
                bias,
                bool_mask[begin:end],
                stats[begin:end],
                output[begin:end],
                grad_output[begin:end],
                scale,
                trusted_prefix_mask=trusted_prefix_mask,
            )
            query_grad[begin:end].copy_(chunk_grads[0])
            key_grad[begin:end].copy_(chunk_grads[1])
            value_grad[begin:end].copy_(chunk_grads[2])
            bias_grad.add_(chunk_grads[3].float())
        return query_grad, key_grad, value_grad, bias_grad.to(dtype=bias.dtype)
    q_grad = torch.empty_strided(
        query.shape, query.stride(), device=query.device, dtype=query.dtype
    )
    k_grad = torch.empty_strided(
        key.shape, key.stride(), device=key.device, dtype=key.dtype
    )
    v_grad = torch.empty_strided(
        value.shape, value.stride(), device=value.device, dtype=value.dtype
    )
    bias_grad4 = torch.empty_like(bias4)
    workspace = torch.empty(
        plan.workspace_bytes,
        device=query.device,
        dtype=torch.uint8,
    )
    (
        q_desc,
        k_desc,
        v_desc,
        output_desc,
        grad_output_desc,
        stats_desc,
        bias_desc,
        q_grad_desc,
        k_grad_desc,
        v_grad_desc,
        bias_grad_desc,
        sequence_q_desc,
        sequence_kv_desc,
    ) = plan.descriptors
    variant_pack = {
        q_desc: query,
        k_desc: key,
        v_desc: value,
        output_desc: output,
        grad_output_desc: grad_output,
        stats_desc: stats,
        bias_desc: bias4,
        q_grad_desc: q_grad,
        k_grad_desc: k_grad,
        v_grad_desc: v_grad,
        bias_grad_desc: bias_grad4,
    }
    if use_padding_mask:
        variant_pack[sequence_q_desc] = sequence_q
        variant_pack[sequence_kv_desc] = sequence_kv
    plan.graph.execute(variant_pack, workspace)
    return q_grad, k_grad, v_grad, bias_grad4[0]


def clear_cudnn_backward_plan_cache() -> None:
    """Release shape-specialized research plans and their Python metadata."""

    _build_backward_plan.cache_clear()
