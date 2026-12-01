"""Request-local, fixed-order FP32 reduction with BF16 input and output.

The portable Triton implementation is used only by an opt-in inference profile.
"""

from __future__ import annotations

from functools import lru_cache

from opendde_kernel.ops.stable_atom_to_token import prepare


def _version(tensor):
    try:
        return int(tensor._version)
    except RuntimeError as exc:
        if "Inference tensors do not track version counter" not in str(exc):
            raise
        return None


class RequestPlan:
    """Cache only versioned input within one owned prediction."""

    def __init__(self, builder=prepare):
        self._builder = builder
        self._source = None
        self._identity = None
        self._plan = None
        self._borrowed = {}
        self.builds = 0
        self.hits = 0

    def lookup(self, index, n_token):
        identity = (_version(index), n_token)
        if identity[0] is not None and index is self._source and identity == self._identity:
            self._borrowed[id(index), identity] = (index, self._plan)
            self.hits += 1
            return self._plan
        flat = index if index.ndim == 1 else index[0]
        # Unversioned indices still go through the original validated content path.
        plan = self._builder(flat, n_token)
        self._source, self._identity, self._plan = index, identity, plan
        self.builds += 1
        return plan

    def verify(self, same):
        """Refuse publication if a reused, frozen map no longer matches."""
        for index, plan in self._borrowed.values():
            flat = index if index.ndim == 1 else index[0]
            if not same(flat, plan.index_snapshot):
                raise RuntimeError("diffusion atom map changed during request")


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ordered_fp32(X, ORDER, OFFSETS, COUNTS, Y,
                     C: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                     B: tl.constexpr):
        token = tl.program_id(0)
        channel = tl.program_id(1) * B + tl.arange(0, B)
        start = tl.load(OFFSETS + token)
        stop = tl.load(OFFSETS + token + 1)
        acc = tl.full((B,), 0, tl.float32)
        for i in range(start, stop):
            atom = tl.load(ORDER + i)
            value = tl.load(X + atom * S0 + channel * S1, channel < C, other=0)
            acc = acc + value.to(tl.float32)
        count = tl.maximum(tl.load(COUNTS + token), 1).to(tl.float32)
        tl.store(Y + token * C + channel, (acc / count).to(tl.bfloat16), channel < C)

    return ordered_fp32


def ordered_mean(x, index, n_token, plan_cache):
    import torch
    import triton

    if (x.ndim != 3 or x.shape[0] != 1 or x.dtype != torch.bfloat16 or not x.is_cuda
            or tuple(index.shape) not in ((x.shape[1],), (1, x.shape[1]))
            or index.device != x.device or index.dtype not in (torch.int32, torch.int64)
            or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()):
        raise ValueError("unsupported ordered-mean input")
    x = x[0]
    plan = plan_cache.lookup(index, n_token)
    result = x.new_empty((n_token, x.shape[-1]))
    _kernel()[(n_token, triton.cdiv(x.shape[-1], 128))](
        x, plan.order, plan.offsets, plan.counts, result,
        x.shape[-1], x.stride(0), x.stride(1), 128, num_warps=4, enable_fp_fusion=False,
    )
    return result.unsqueeze(0)
