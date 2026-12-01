"""Ordered bias-add/softmax with the public Torch rounding contract."""
from opendde_kernel.ops.cuda_library import load_cuda_library
from opendde_kernel.ops.softmax_backward import softmax_backward

_REGISTERED = set()


def bias_softmax(scores, mask_bias, triangle_bias, *, library_path=None, implementation='warp'):
    import torch

    if implementation not in ('warp', 'split', 'auto'):
        raise ValueError('implementation must be warp, split, or auto')
    selected = implementation
    if selected == 'auto':
        # Match the raw-mask path's local row-byte crossover. BF16 metadata
        # must keep its original mask-bias arithmetic, not be promoted merely
        # to enter the FP32 raw-mask kernel.
        selected = 'split' if scores.size(-1) * scores.element_size() >= 1024 else 'warp'
    name = 'bias_softmax_split' if selected == 'split' else 'bias_softmax'
    load_cuda_library(library_path)
    if name not in _REGISTERED:
        def setup(ctx, inputs, output):
            ctx.save_for_backward(output)
            ctx.shapes = [x.shape for x in inputs]
            ctx.dtypes = [x.dtype for x in inputs]

        def backward(ctx, grad):
            (out,) = ctx.saved_tensors
            ds = softmax_backward(grad, out, library_path=library_path)
            # Public in-place AddBackward reduces in score dtype, then converts
            # to the bias input dtype. Converting before sum changes BF16 dBias.
            return tuple(
                ds.sum_to_size(shape).to(dtype) if needed else None
                for dtype, shape, needed in zip(ctx.dtypes, ctx.shapes, ctx.needs_input_grad)
            )

        torch.library.register_autograd('lifernel::' + name, backward, setup_context=setup)
        torch.library.register_fake(
            'lifernel::' + name, lambda scores, mask_bias, triangle_bias: torch.empty_like(scores)
        )
        _REGISTERED.add(name)
    return getattr(torch.ops.lifernel, name)(scores, mask_bias, triangle_bias)


def mask_bias_softmax(
    scores,
    mask,
    triangle_bias,
    inf,
    *,
    library_path=None,
    implementation="warp",
):
    """Fuse raw-mask bias construction with ordered bias-add and softmax.

    The mask is metadata rather than a differentiable model input.  Backward
    preserves the public softmax derivative and triangle-bias reduction while
    avoiding construction of the score-sized mask-bias tensor.
    """
    import torch

    if implementation not in ("warp", "split", "auto"):
        raise ValueError("implementation must be warp, split, or auto")
    if mask.requires_grad:
        raise NotImplementedError("a differentiable attention mask is not supported")
    load_cuda_library(library_path)
    # The register-resident warp family wins for narrow rows.  Once one row
    # reaches 1 KiB, preserving Torch's tuned row-softmax after one fused add
    # pass is faster.  Use bytes rather than a model sequence-length special
    # case so dtype and local sharding naturally affect the decision.
    selected = implementation
    if selected == "auto":
        selected = (
            "split"
            if scores.size(-1) * scores.element_size() >= 1024
            else "warp"
        )
    name = (
        "mask_bias_softmax_split"
        if selected == "split"
        else "mask_bias_softmax"
    )
    if name not in _REGISTERED:
        def setup(ctx, inputs, output):
            scores, mask, triangle_bias, inf = inputs
            del mask, inf
            ctx.save_for_backward(output)
            ctx.score_shape = scores.shape
            ctx.score_dtype = scores.dtype
            ctx.bias_shape = triangle_bias.shape
            ctx.bias_dtype = triangle_bias.dtype

        def backward(ctx, grad):
            (out,) = ctx.saved_tensors
            ds = softmax_backward(grad, out, library_path=library_path)
            dscore = (
                ds.sum_to_size(ctx.score_shape).to(ctx.score_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            dbias = (
                ds.sum_to_size(ctx.bias_shape).to(ctx.bias_dtype)
                if ctx.needs_input_grad[2]
                else None
            )
            return dscore, None, dbias, None

        torch.library.register_autograd(
            "lifernel::" + name, backward, setup_context=setup
        )
        torch.library.register_fake(
            "lifernel::" + name,
            lambda scores, mask, triangle_bias, inf: torch.empty_like(scores),
        )
        _REGISTERED.add(name)
    return getattr(torch.ops.lifernel, name)(scores, mask, triangle_bias, inf)
