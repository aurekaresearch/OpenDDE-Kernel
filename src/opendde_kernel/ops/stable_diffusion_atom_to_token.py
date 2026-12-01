"""Opt-in NEW policy: source-order FP32 atom mean, BF16 input/output.

This is not the native unordered BF16 scatter's bitwise contract. No import or
environment variable activates it. Existing B1 CUDA arithmetic is reused
unchanged; CPU/no-Triton uses the same fixed source ordering with Torch FP32
adds and division. Cross-device bitwise identity is not a qualification claim.
"""

from opendde_kernel.arch import Unsupported
from opendde_kernel.ops.converged_ordered_mean import ordered_mean


def ordered_diffusion_mean(x, index, n_token, plan_cache, *, stats=None):
    """Return [B,Ntoken,C]; one shared 1-D atom map, arbitrary positive B."""
    import torch

    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        raise Unsupported("compiled diffusion atom mean is not qualified")
    if (not isinstance(x, torch.Tensor) or not isinstance(index, torch.Tensor)
            or x.ndim != 3 or x.shape[0] < 1 or x.dtype != torch.bfloat16
            or x.layout != torch.strided or index.layout != torch.strided
            or index.ndim != 1 or index.numel() != x.shape[1]
            or index.dtype not in (torch.int32, torch.int64)
            or index.device != x.device or x.device.type not in ("cpu", "cuda")
            or any(stride < 0 for stride in x.stride()) or torch.is_grad_enabled()):
        raise Unsupported("BF16 inference [B,Natom,C] and same-device 1-D integer map required")
    if n_token is not None and (type(n_token) is not int or n_token < 0):
        raise Unsupported("nonnegative token count or source-compatible None required")
    if x.is_cuda:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise Unsupported("diffusion atom mean graph capture is not qualified")
    plan = plan_cache.lookup(index, n_token)
    n_token = plan.n_token
    if not n_token or not x.shape[2]:
        return x.new_empty((x.shape[0], n_token, x.shape[2]))
    use_triton = False
    if x.is_cuda and torch.cuda.get_device_capability(x.device) >= (8, 0):
        try:
            import triton  # noqa: F401 - availability, not a silent compile-failure fallback
        except ImportError:
            pass
        else:
            use_triton = True
    if use_triton:
        # Preserve the existing B1 implementation's bytes and rounding points.
        result = torch.cat([ordered_mean(x[b:b + 1], index, n_token, plan_cache)
                            for b in range(x.shape[0])], dim=0)
        member, calls = "triton_b1", int(x.shape[0])
    else:
        result = torch.zeros((x.shape[0], n_token, x.shape[2]),
                             dtype=torch.float32, device=x.device)
        for position in range(plan.max_count):
            offsets = plan.offsets[:-1] + position
            active = offsets < plan.offsets[1:]
            atoms = plan.order[offsets.clamp(max=x.shape[1] - 1)]
            values = x.index_select(1, atoms).float()
            result = result + torch.where(active[None, :, None], values, 0.0)
        result = (result / plan.counts.clamp(min=1).float()[None, :, None]).to(x.dtype)
        member, calls = "torch_fp32_source_order", 1
    if stats is not None:
        stats[member] = stats.get(member, 0) + calls
    return result
