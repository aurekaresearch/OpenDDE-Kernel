"""Inference-only projection epilogue with explicit mutation ownership."""
from opendde_kernel.ops.cuda_library import load_cuda_library

_REGISTERED = False


def inplace_projection_epilogue(logits, projection, mask, *, library_path=None):
    """Overwrite caller-owned logits with round(round(sigmoid(logits)*p)*mask)."""
    import torch
    global _REGISTERED
    if torch.is_grad_enabled():
        raise RuntimeError("in-place projection epilogue requires disabled autograd")
    load_cuda_library(library_path)
    if not _REGISTERED:
        @torch.library.register_fake("lifernel::inplace_projection_epilogue_")
        def fake(logits, projection, mask):
            return None
        _REGISTERED = True
    torch.ops.lifernel.inplace_projection_epilogue_(logits, projection, mask)
    return logits
