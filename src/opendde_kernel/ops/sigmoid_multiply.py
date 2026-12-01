"""Experimental ordered sigmoid/multiply fusion; not selected automatically."""

from opendde_kernel.ops.cuda_library import load_cuda_library

_REGISTERED = False


def sigmoid_multiply(value, logits, *, library_path=None):
    import torch
    global _REGISTERED
    load_cuda_library(library_path)
    if not _REGISTERED:
        def setup_context(ctx, inputs, output):
            del output
            ctx.save_for_backward(*inputs)

        def backward(ctx, grad):
            value, logits = ctx.saved_tensors
            if torch.is_grad_enabled():
                gate = torch.sigmoid(logits)
                return grad * gate, torch.ops.aten.sigmoid_backward(grad * value, gate)
            return torch.ops.lifernel.sigmoid_multiply_backward(grad, value, logits)

        def fake(value, logits):
            # Use meta pointwise propagation to retain TensorIterator layout.
            return value * torch.sigmoid(logits)

        def fake_backward(grad, value, logits):
            gate = torch.sigmoid(logits)
            return grad * gate, torch.ops.aten.sigmoid_backward(grad * value, gate)

        torch.library.register_autograd("lifernel::sigmoid_multiply", backward,
                                        setup_context=setup_context)
        torch.library.register_fake("lifernel::sigmoid_multiply", fake)
        torch.library.register_fake("lifernel::sigmoid_multiply_backward", fake_backward)
        _REGISTERED = True
    return torch.ops.lifernel.sigmoid_multiply(value, logits)
