"""First-order softmax derivative with the public Torch dtype-rounding order."""
from opendde_kernel.ops.cuda_library import load_cuda_library

_REGISTERED = False


def softmax_backward(grad, probability, *, library_path=None):
    import torch

    # First-order CUDA matches Torch's persistent, aligned long-row and general
    # long-row reduction trees. Higher-order differentiation stays native.
    if (torch.is_grad_enabled() or probability.device.type != "cuda"
            or probability.dtype not in (torch.float32, torch.bfloat16)
            or probability.ndim == 0 or not 0 < probability.size(-1) < 2**31 - 1):
        return torch.ops.aten._softmax_backward_data(
            grad, probability, -1, probability.dtype
        )
    load_cuda_library(library_path)
    global _REGISTERED
    if not _REGISTERED:
        torch.library.register_fake(
            "lifernel::softmax_backward_fused",
            lambda grad, probability: torch.empty_like(probability,
                                                       memory_format=torch.contiguous_format),
        )
        _REGISTERED = True
    return torch.ops.lifernel.softmax_backward_fused(
        grad.contiguous(), probability.contiguous()
    )
