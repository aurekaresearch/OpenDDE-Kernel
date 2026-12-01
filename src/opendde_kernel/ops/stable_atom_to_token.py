"""Deterministic source-order atom means, an experimental inference row.

BF16 is rounded after EVERY addition and after division. FP32 accumulation is
not substituted for the consumer's BF16 arithmetic. The portable Triton member
uses the same ordered reduction on every supported CUDA architecture. This is
not the unordered scatter implementation's promise of bitwise equivalence.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import weakref

from opendde_kernel.arch import Unsupported

STATS = {"triton": 0, "torch_source_order": 0, "plan_builds": 0, "plan_hits": 0}
_PLANS = OrderedDict()
_MAX_PLANS = 8


@dataclass
class ReductionPlan:
    index_ref: object
    index_snapshot: object
    version: object
    order: object
    offsets: object
    counts: object
    n_token: int
    max_count: int


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None  # Inference tensors require an actual content check.


def prepare(index, n_token=None):
    """Prepare stable source ordering; never cache mutable/unversioned data blindly."""
    import torch
    if not isinstance(index, torch.Tensor):
        raise Unsupported("atom index must be a tensor")
    if index.is_cuda and torch.cuda.is_current_stream_capturing():
        raise Unsupported("ordered atom mean preparation CUDA graph capture is not qualified")
    if n_token is not None and (type(n_token) is not int or n_token < 0):
        raise Unsupported("nonnegative token count or source-compatible None required")
    if index.ndim != 1 or index.dtype not in (torch.int32, torch.int64) or index.layout != torch.strided:
        raise Unsupported("atom index must be a one-dimensional strided integer tensor")
    key = (id(index), str(index.device), index.data_ptr(), tuple(index.shape), tuple(index.stride()), str(index.dtype), n_token)
    version = _version(index)
    cached = _PLANS.get(key)
    if cached is not None and cached.index_ref() is index:
        # The small integer map is checked even when its version is unchanged:
        # inference tensors and raw .data writes must not reuse a stale plan.
        unchanged = (cached.version == version or version is None) and torch.equal(index, cached.index_snapshot)
        if unchanged:
            _PLANS.move_to_end(key)
            STATS["plan_hits"] += 1
            return cached
    maximum_index = int(index.max()) if index.numel() else -1
    if n_token is None:
        n_token = maximum_index + 1  # Same dim_size=None convention as the source.
    if index.numel() and (int(index.min()) < 0 or maximum_index >= n_token):
        raise Unsupported("atom index outside the explicit token range")
    index64 = index.to(torch.int64)
    order = torch.argsort(index64, stable=True)
    counts = torch.bincount(index64, minlength=n_token)
    maximum = int(counts.max()) if counts.numel() else 0
    if maximum > 256:
        raise Unsupported("more than 256 atoms per token: BF16 count semantics unqualified")
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    plan = ReductionPlan(weakref.ref(index), index.clone(), version, order, offsets, counts, n_token, maximum)
    _PLANS[key] = plan
    _PLANS.move_to_end(key)
    while len(_PLANS) > _MAX_PLANS:
        _PLANS.popitem(last=False)
    STATS["plan_builds"] += 1
    return plan


def _torch_mean(x, plan):
    import torch
    result = x.new_zeros((plan.n_token, x.shape[1]))
    if not x.shape[0]:
        return result
    for position in range(plan.max_count):
        offsets = plan.offsets[:-1] + position
        active = offsets < plan.offsets[1:]
        indices = plan.order[offsets.clamp(max=x.shape[0]-1)]
        values = x.index_select(0, indices)
        result = result + torch.where(active[:, None], values, torch.zeros((), device=x.device, dtype=x.dtype))
    return result / plan.counts.clamp(min=1).to(x.dtype)[:, None]


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ordered_mean(X, ORDER, OFFSETS, COUNTS, Y,
                     CHANNELS: tl.constexpr, SX0: tl.constexpr, SX1: tl.constexpr,
                     BLOCK: tl.constexpr):
        token = tl.program_id(0)
        channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        begin = tl.load(OFFSETS + token)
        end = tl.load(OFFSETS + token + 1)
        acc = tl.full((BLOCK,), 0, tl.bfloat16)
        for cursor in range(begin, end):
            atom = tl.load(ORDER + cursor)
            value = tl.load(X + atom * SX0 + channel * SX1, channel < CHANNELS, other=0)
            # Explicitly retain the original BF16 addition's rounding point.
            acc = (acc.to(tl.float32) + value.to(tl.float32)).to(tl.bfloat16)
        count = tl.maximum(tl.load(COUNTS + token), 1).to(tl.float32)
        value = (acc.to(tl.float32) / count).to(tl.bfloat16)
        tl.store(Y + token * CHANNELS + channel, value, channel < CHANNELS)
    return ordered_mean


def stable_mean(x_atom, index, n_token=None):
    """Ordered BF16 mean for a real two-dimensional inference activation.

    Typed refusals are not silently converted to a different numerical policy.
    CPU or CUDA without Triton has an explicit source-order Torch correctness
    member; unexpected compiler/execution failures propagate to the caller.
    """
    import torch
    if not isinstance(x_atom, torch.Tensor) or not isinstance(index, torch.Tensor):
        raise Unsupported("activation and atom index must be tensors")
    if x_atom.ndim != 2 or x_atom.dtype != torch.bfloat16 or x_atom.layout != torch.strided:
        raise Unsupported("ordered atom mean requires a two-dimensional BF16 activation")
    if x_atom.shape[0] != index.numel() or x_atom.device != index.device or any(s < 0 for s in x_atom.stride()):
        raise Unsupported("atom/index shape, device or layout mismatch")
    if torch.is_grad_enabled() and x_atom.requires_grad:
        raise Unsupported("ordered atom mean is inference-only")
    if x_atom.is_cuda and torch.cuda.is_current_stream_capturing():
        raise Unsupported("ordered atom mean CUDA graph capture is not qualified")
    plan = prepare(index, n_token)
    use_triton = x_atom.is_cuda and torch.cuda.get_device_capability(x_atom.device) >= (8, 0)
    if use_triton:
        try:
            import triton
        except ImportError:
            use_triton = False
    if not use_triton:
        STATS["torch_source_order"] += 1
        return _torch_mean(x_atom, plan)
    output = torch.empty((plan.n_token, x_atom.shape[1]), dtype=x_atom.dtype, device=x_atom.device)
    if not x_atom.shape[1] or not plan.n_token:
        return output
    with torch.cuda.device(x_atom.device):
        _kernel()[(plan.n_token, triton.cdiv(x_atom.shape[1], 128))](
            x_atom, plan.order, plan.offsets, plan.counts, output,
            x_atom.shape[1], x_atom.stride(0), x_atom.stride(1), 128, num_warps=4,
            enable_fp_fusion=False,
        )
    STATS["triton"] += 1
    return output


def reset_cache():
    _PLANS.clear()
