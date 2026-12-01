"""OpenDDE-Kernel training/inference bridge for the FlashPairformer forward family.

The forward dataflow is one member of the FlashPairformer triangle-attention
family, selected by the device's compute capability:

* cc 8.0 (A100/A800): the vendored Apache-2.0 SM80 implementation
  (``_vendor/flashpairformer_sm80``: mma.sync / ldmatrix / cp.async);
* cc 9.0 (H100/H200/H20): OpenDDE-Kernel's own Gluon member
  (``ops/triattn_sm90``: TMA + wgmma + mbarrier ring, warp-specialized);
* cc 12.0 (RTX PRO Blackwell): the vendored CUDA member built with SM120 geometry;
* other BF16-capable devices: portable Triton, also used if a native member
  fails to build or load.

Both members share one contract (strided ``[I,H,S,D]`` operands read in place,
fp32 pair bias, per-row key masks, log2-domain LSE, query-major output
storage).  OpenDDE-Kernel owns the OpenDDE layout boundary, natural-log LSE
conversion and first-order pair-bias derivative.  This keeps the
high-throughput forward usable for both inference and training without a
BioIR/cuEq runtime dependency. Unsupported devices report
``flashpairformer_available() == False`` and callers retain their canonical
two-pass / BioIR / Torch routes. A support predicate is not a hardware
qualification: inspect the selected member and its device-specific evidence.
"""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict
from functools import lru_cache

# A dense OpenDDE crop mask is shared by every Pairformer block.  Calling
# ``torch.all(...).item()`` in every attention launches a reduction and forces
# a host/device synchronization, which erases a material part of the fused
# kernel win at stack level.  Cache only the validated property, keyed by the
# tensor storage/version, and keep the cache deliberately small so allocator
# pointer reuse cannot retain stale decisions indefinitely.
_DENSE_MASK_CACHE: OrderedDict[
    tuple[object, ...], tuple[weakref.ReferenceType, bool]
] = OrderedDict()
_DENSE_MASK_CACHE_SIZE = 32
_CALLS = {"inference": 0, "training": 0}


def _mask_is_dense(mask) -> bool:
    import torch

    try:
        version = getattr(mask, "_version", 0)
    except RuntimeError:
        # Inference-mode tensors have no version counter and can be mutated
        # without one. Recheck their contents instead of either crashing or
        # caching a potentially stale dense-mask decision.
        return bool(torch.all(mask).item())
    key = (
        mask.device.type,
        mask.device.index,
        mask.data_ptr(),
        mask.numel(),
        tuple(mask.shape),
        tuple(mask.stride()),
        version,
    )
    cached = _DENSE_MASK_CACHE.get(key)
    if cached is not None and cached[0]() is mask:
        _DENSE_MASK_CACHE.move_to_end(key)
        return cached[1]

    dense = bool(torch.all(mask).item())
    # Retain only a weak identity guard.  CUDA's allocator may reuse an old
    # data pointer for a different mask with the same shape/version; treating
    # that as the cached dense tensor would silently bypass the gradient gate.
    _DENSE_MASK_CACHE[key] = (weakref.ref(mask), dense)
    _DENSE_MASK_CACHE.move_to_end(key)
    while len(_DENSE_MASK_CACHE) > _DENSE_MASK_CACHE_SIZE:
        _DENSE_MASK_CACHE.popitem(last=False)
    return dense


@lru_cache(maxsize=1)
def _forward_module():
    # OpenDDE currently uses D=32.  Building only that instantiation reduces
    # first-use compile time while unsupported widths fail closed upstream.
    os.environ.setdefault("TRIATTN_SM80_DIMS", "32")
    from opendde_kernel._vendor.flashpairformer_sm80 import triattn_sm80

    return triattn_sm80


def _sm90_module():
    from opendde_kernel.ops import triattn_sm90

    return triattn_sm90


def _triton_module():
    from opendde_kernel.ops import triattn_triton

    return triattn_triton


# The FlashPairformer kernel family (``opendde_kernel.arch``): native members by exact compute capability, the portable Triton
# member for every other device with bf16 tensor cores (cc >= 8.0: A10/L40-class 8.6/8.9, Blackwell data-center 10.0/10.3,
# RTX PRO Blackwell 12.x, future parts), which the Triton JIT compiles for that device on first use.  A native member whose
# extension cannot be loaded or built (no nvcc, ABI mismatch, no Gluon) is skipped with its error recorded and the next member
# serves; ``flashpairformer_member_report()`` tells which member a device ended up with and why.  Loaders are looked up by name at
# resolution time (tests monkeypatch them).
from opendde_kernel import arch as _arch


def _load_sm80():
    module = _forward_module()
    module._build()        # packaged .so or nvcc JIT: surfaces a missing toolchain / ABI mismatch here, not mid-forward
    return module


def _describe_tiles(module, prof):
    name = getattr(module, "__name__", "")
    if name.endswith("triattn_sm90"):
        return module.geometry(f"cuda:{prof.index}")
    if name.endswith("triattn_triton"):
        return module.tiles(f"cuda:{prof.index}")
    if prof is not None and tuple(getattr(prof, "cc", ())) == (12, 0):
        return "vendored sm80 kernel, SM120 build (-DTS_SM120 geometry, <= 99 KiB smem; see runtime.architecture)"
    return "vendored sm80 geometry (see triattn_sm80.geometry)"


def _warm_member(module, device):
    if hasattr(module, "warm"):
        module.warm(device)
    elif hasattr(module, "_build"):
        module._build()


FAMILY = _arch.register_family(_arch.KernelFamily(
    "flashpairformer",
    [
        _arch.Member("sm80", load=lambda: _load_sm80(), supports=_arch.cc_is((8, 0)), priority=20, numerics="class",
                     warm=_warm_member, describe=_describe_tiles, note="native member",),            # A100 / A800: vendored CUDA (packaged .so or nvcc JIT)
        _arch.Member("sm90", load=lambda: _sm90_module(), supports=_arch.cc_is((9, 0)), priority=20, numerics="class",
                     warm=_warm_member, describe=_describe_tiles, note="native member",),            # H100 / H200 / H20: Gluon (TMA + wgmma)
        _arch.Member("sm120", load=lambda: _load_sm80(), supports=_arch.cc_is((12, 0)), priority=20, numerics="class",
                     warm=_warm_member, describe=_describe_tiles, note="native member",),            # RTX PRO Blackwell: the sm80 mma.sync kernel built for sm_120 (-DTS_SM120, <= 99 KiB smem)
        _arch.Member("triton", load=lambda: _triton_module(), supports=_arch.cc_at_least((8, 0), "bf16 tensor cores"), priority=10,
                     numerics="class", tunable=True, warm=_warm_member, describe=_describe_tiles, note="portable Triton member",),
    ],
    env="LIFERNEL_FLASHPAIRFORMER_MEMBER",
    description="triangle attention forward: q/k/v [I,H,S,D] bf16 strided, fp32 pair bias, per-row key mask, log2 LSE",
    minimum=_arch.cc_at_least((8, 0), "no bf16 tensor cores"),
))
_NATIVE_MEMBERS = {(8, 0): "sm80", (9, 0): "sm90", (12, 0): "sm120"}
_RESOLVED = FAMILY._cache      # (device index, cc) -> Resolved; tests clear it between fake devices
_REGISTERED: dict = {}         # cc -> member name registered at run time (see register_member)


def register_member(compute_capability, name: str, loader) -> None:
    """Register an architecture-specific member at run time, e.g. from a plug-in package.

    ``compute_capability`` is ``(major, minor)``; ``loader()`` must return a module exposing ``triangle_attention(...)`` with the
    family contract (and ``warm(device)`` / ``_build()`` for preloading).  A registered member takes precedence over the built-in
    table for that capability; the resolution cache is cleared so already-seen devices pick it up on their next call.
    """

    cc = tuple(int(x) for x in compute_capability)
    if len(cc) != 2 or not name or not callable(loader):
        raise ValueError("register_member(compute_capability=(major, minor), name, loader)")
    previous = _REGISTERED.get(cc)
    if previous is not None and previous != name:
        FAMILY.unregister(previous)
    _REGISTERED[cc] = name
    FAMILY.register(_arch.Member(name, load=loader, supports=_arch.cc_is(cc), priority=30, numerics="class",
                                 warm=_warm_member, describe=_describe_tiles, note="registered member"))


def unregister_member(compute_capability) -> None:
    name = _REGISTERED.pop(tuple(int(x) for x in compute_capability), None)
    if name is not None:
        FAMILY.unregister(name)


def registered_members() -> dict:
    """``{cc: name}`` of the built-in native members plus run-time registrations (registrations win)."""

    out = dict(_NATIVE_MEMBERS)
    out.update(_REGISTERED)
    return out


def _device_of(device):
    import torch

    index = _arch.device_index(device)
    return None if index is None else torch.device("cuda", index)


def _resolve_member(device):
    """``(name, module, reason)`` for ``device`` -- ``(None, None, reason)`` when it has no member."""

    r = FAMILY.resolve(device)
    return r.name, r.impl, r.reason


def flashpairformer_member(device=None):
    """Return ``(name, module)`` of the FlashPairformer member for ``device`` (default: current CUDA device), or ``(None, None)``.

    The member module exposes ``triangle_attention(q, k, v, bias, mask=, scale=, return_lse=, output_query_major=)`` and
    ``warm()``/``_build()``.  Resolution is cached per device; the native extension or Triton kernel is built on first use.
    """

    name, module, _ = _resolve_member(device)
    return name, module


def flashpairformer_member_name(device=None) -> str | None:
    """The member name (``"sm80"``, ``"sm90"``, ``"triton"`` or a registered plug-in) for ``device``, or ``None`` when the device has no member."""

    return _resolve_member(device)[0]


def flashpairformer_member_report(device=None) -> dict:
    """Member, compute capability, reason, numerics and tile/geometry of ``device`` for doctor / runner reports."""

    return FAMILY.report(device)


def flashpairformer_available(device=None) -> bool:
    """Whether a FlashPairformer forward member exists for ``device``."""

    return flashpairformer_member_name(device) is not None


def flashpairformer_requested() -> bool:
    """Whether the caller asked for the FlashPairformer family.

    ``LIFERNEL_FLASHPAIRFORMER_SM80=1`` is the historical switch (it predates
    the sm90 member and keeps working on every architecture);
    ``LIFERNEL_FLASHPAIRFORMER=1`` is the architecture-neutral spelling.
    """

    return (
        os.environ.get("LIFERNEL_FLASHPAIRFORMER", "0") == "1"
        or os.environ.get("LIFERNEL_FLASHPAIRFORMER_SM80", "0") == "1"
    )


def preload_flashpairformer_attention(device=None) -> None:
    """Load/compile the member for this device before the first timed model call.

    cc 8.0: binary wheels resolve the packaged shared object here, source
    checkouts may JIT-build it.  cc 9.0: the Gluon member is compiled by the
    Triton JIT (seconds) on a tiny problem.  In either case the one-time work
    belongs to model preparation, not to the first Pairformer forward.  A
    device without a member is a no-op (its callers never route here).
    """

    FAMILY.warm(device)


def _validate(query, key, value, mask, pair_bias) -> None:
    import torch

    if query.ndim != 5 or query.shape[0] != 1:
        raise ValueError("FlashPairformer bridge requires Q [1,outer,S,H,D]")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError("FlashPairformer bridge requires matching Q/K/V")
    if query.dtype is not torch.bfloat16:
        raise TypeError("FlashPairformer bridge currently supports BF16")
    if query.shape[-1] != 32:
        raise ValueError("FlashPairformer bridge currently supports D=32")
    if pair_bias.shape != (1, query.shape[3], query.shape[2], query.shape[2]):
        raise ValueError("pair bias must be [1,H,S,S]")
    if mask.shape != (1, query.shape[1], query.shape[2]):
        raise ValueError("mask must be [1,outer,S]")
    if mask.dtype is not torch.bool:
        raise TypeError("mask must be bool")
    if not all(
        tensor.is_cuda and tensor.device == query.device
        for tensor in (key, value, mask, pair_bias)
    ):
        raise ValueError("all inputs must share one CUDA device")


def _member_for(tensor):
    name, flash = flashpairformer_member(tensor.device)
    if flash is None:
        raise NotImplementedError(
            "FlashPairformer has no forward member for compute capability "
            f"{tuple(__import__('torch').cuda.get_device_capability(tensor.device))}; "
            "callers must check flashpairformer_available() first"
        )
    _CALLS[name] = _CALLS.get(name, 0) + 1
    return flash


def _forward(query, key, value, mask, pair_bias, *, return_lse: bool):
    flash = _member_for(query)
    output_head_major = flash.triangle_attention(
        query[0].permute(0, 2, 1, 3),
        key[0].permute(0, 2, 1, 3),
        value[0].permute(0, 2, 1, 3),
        pair_bias,
        mask=mask[0],
        scale=1.0 / math.sqrt(query.shape[-1]),
        return_lse=return_lse,
        # The bridge returns canonical [I,S,H,D].  Write that physical
        # layout directly and expose its [I,H,S,D] view to the CUDA ABI;
        # the permutation below then becomes metadata-only in both forward
        # and the saved training state.
        output_query_major=True,
    )
    if not return_lse:
        return (
            output_head_major.permute(0, 2, 1, 3)
            .unsqueeze(0)
            .contiguous()
        )
    output_head_major, lse_log2 = output_head_major
    output = (
        output_head_major.permute(0, 2, 1, 3).unsqueeze(0).contiguous()
    )
    # Upstream exposes log2-domain LSE.  OpenDDE-Kernel's derivative consumes the
    # mathematically equivalent natural-log LSE.
    lse = lse_log2.mul(math.log(2.0)).contiguous()
    return output, lse


class _FlashPairformerAttentionMethods:
    @staticmethod
    def forward(ctx, query, key, value, mask, pair_bias):
        # The current derivative has no mask input.  Accepted crop-training
        # cells are dense; padded differentiable calls fail closed instead of
        # silently producing gradients for masked keys.
        if not _mask_is_dense(mask):
            raise ValueError(
                "FlashPairformer training requires a dense mask; padded "
                "training must use the compatibility path"
            )
        output, lse = _forward(
            query, key, value, mask, pair_bias, return_lse=True
        )
        ctx.scale = 1.0 / math.sqrt(query.shape[-1])
        ctx.save_for_backward(query, key, value, pair_bias, output, lse)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("FlashPairformer bridge supports first-order gradients")
        query, key, value, pair_bias, output, lse = ctx.saved_tensors
        from opendde_kernel.ops.flash_pair_bias_backward import flash_pair_bias_backward

        dq, dk, dv, dbias = flash_pair_bias_backward(
            query[0],
            key[0],
            value[0],
            pair_bias[0].float(),
            lse,
            output[0],
            grad_output[0].contiguous(),
            ctx.scale,
        )
        return (
            dq.unsqueeze(0).to(query.dtype),
            dk.unsqueeze(0).to(key.dtype),
            dv.unsqueeze(0).to(value.dtype),
            None,
            dbias.unsqueeze(0).to(pair_bias.dtype),
        )


@lru_cache(maxsize=1)
def _autograd_function():
    import torch

    class _FlashPairformerAttention(torch.autograd.Function):
        forward = staticmethod(_FlashPairformerAttentionMethods.forward)
        backward = staticmethod(_FlashPairformerAttentionMethods.backward)

    return _FlashPairformerAttention


def flashpairformer_attention(
    query,
    key,
    value,
    mask,
    pair_bias,
    *,
    save_backward_state: bool,
):
    """Execute the FlashPairformer forward with OpenDDE-Kernel inference/training semantics."""

    _validate(query, key, value, mask, pair_bias)
    _CALLS["training" if save_backward_state else "inference"] += 1
    if save_backward_state:
        return _autograd_function().apply(query, key, value, mask, pair_bias)

    import torch

    from opendde_kernel.execution_mode import explicit_inference_mode

    with explicit_inference_mode(), torch.no_grad():
        return _forward(
            query, key, value, mask, pair_bias, return_lse=False
        )


def flashpairformer_attention_projected(
    query,
    key,
    value,
    mask,
    pair_bias,
):
    """Run inference directly on OpenDDE-Kernel's projected ``[..., I,H,S,D]`` layout.

    Both FlashPairformer members accept this strided head-major contract.
    Routing it through BioIR's canonical ``[..., I,S,H,D]`` boundary copied
    Q, K, V and the output once per direction, only to undo those copies at
    the caller.  Keep this narrow entry point inference-only; the existing
    canonical bridge continues to own the accepted training derivative.
    """

    import torch

    if torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (query, key, value, pair_bias)
    ):
        raise RuntimeError("projected FlashPairformer entry point is inference-only")
    if query.ndim not in (4, 5):
        raise ValueError("projected Q/K/V must be [I,H,S,D] or [B,I,H,S,D]")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError("projected FlashPairformer requires matching Q/K/V")
    if query.dtype is not torch.bfloat16 or query.shape[-1] != 32:
        raise TypeError("projected FlashPairformer requires BF16 with D=32")
    if not flashpairformer_available(query.device):
        raise NotImplementedError(
            "projected FlashPairformer has no member for this device; check flashpairformer_available() first"
        )

    _CALLS["inference"] += 1
    flash = _member_for(query)
    with torch.no_grad():
        return flash.triangle_attention(
            query,
            key,
            value,
            pair_bias,
            mask=mask,
            scale=1.0 / math.sqrt(query.shape[-1]),
            return_lse=False,
            # The public functional boundary transposes H/S immediately
            # after this call and then flattens H*D for gate/output GEMMs.
            # Ask the stride-aware kernel to write that final physical layout
            # directly, eliminating one multi-gigabyte copy per direction.
            output_query_major=True,
        )


def flashpairformer_attention_calls() -> dict[str, int]:
    """Return per-process dispatch counts for acceptance evidence (``inference``/``training`` plus one count per member)."""

    return dict(_CALLS)
