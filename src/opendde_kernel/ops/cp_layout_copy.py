"""Bit-preserving channel-to-row materialization for source CP normalization.

This changes storage layout only. The consumer's original LayerNorm still
performs normalization and controls all arithmetic rounding points.
"""
import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources


_DECLINED = {}


@triton.jit
def _channel_to_rows(source, target, N: tl.constexpr, C: tl.constexpr,
                     S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                     BJ: tl.constexpr, BC: tl.constexpr):
    row = tl.program_id(2).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BJ + tl.arange(0, BJ)
    c = tl.program_id(1).to(tl.int64) * BC + tl.arange(0, BC)
    values = tl.load(source + c[:, None] * S0 + row * S1 + j[None, :] * S2,
                     mask=(c[:, None] < C) & (j[None, :] < N), other=0)
    tl.store(target + (row * N + j[:, None]) * C + c[None, :],
             tl.trans(values), mask=(j[:, None] < N) & (c[None, :] < C))


def source_pair_rows(value, count, n, *, stats=None):
    """Use a portable tiled copy or retain the original source tensor view.

    Only compiler/resource admission failures fall back. OOM, runtime faults
    and illegal memory accesses are not swallowed or retried. Failed compile
    signatures are remembered within the process; seeds/consumers are not keys.
    """
    if (value.ndim != 3 or not 0 < count <= value.shape[1]
            or not 0 < n <= value.shape[2] or value.shape[0] < 1
            or not value.is_cuda or value.dtype != torch.bfloat16
            or any(stride <= 0 for stride in value.stride())):
        raise ValueError('source layout copy requires valid positive-stride CUDA BF16 planes')
    key=(value.device.index,value.dtype,tuple(value.shape),tuple(value.stride()),count,n)

    def fallback(reason):
        if stats is not None:
            stats['torch_fallback_calls'] += 1
            stats['reasons'][reason] = stats['reasons'].get(reason,0)+1
        return value[:, :count, :n].permute(1, 2, 0)

    if key in _DECLINED:
        return fallback(_DECLINED[key])
    result=torch.empty((count,n,value.shape[0]),device=value.device,dtype=value.dtype)
    try:
        # The actual-window screen found all three tiles equivalent in cost;
        # use one balanced geometry, not a per-fixture measured winner table.
        _channel_to_rows[(triton.cdiv(n,64),triton.cdiv(value.shape[0],32),count)](
            value,result,n,value.shape[0],*value.stride(),BJ=64,BC=32,num_warps=4)
    except (CompilationError,OutOfResources) as error:
        reason=type(error).__name__
        _DECLINED[key]=reason
        del result
        return fallback(reason)
    if stats is not None:
        stats['triton_calls'] += 1
    return result
