"""Backend-independent online-softmax state composition.

The operation is deliberately separate from BioIR and process-group code so
the same deterministic rank order can be reused by future CUDA, backward, and
Ring implementations.
"""

from __future__ import annotations

_COMPILED_MERGE = None
_COMPILED_FP32_MERGE = None
_COMPILED_INPLACE_MERGE = None


def merge_attention_output_lse(left_output, left_lse, right_output, right_lse):
    """Merge disjoint K/V blocks represented by attention output and LSE.

    Inputs must describe the same query rows.  Output accumulation is FP32 and
    the returned value is rounded once to ``left_output.dtype``.  Callers must
    invoke this function in a fixed rank order when reproducibility matters.
    """

    import torch

    if left_output.shape != right_output.shape:
        raise ValueError("attention block outputs must have identical shapes")
    if left_lse.shape != right_lse.shape:
        raise ValueError("attention block LSE tensors must have identical shapes")
    if left_output.shape[:-1] != left_lse.shape[:-1] or left_lse.shape[-1] != 1:
        raise ValueError("LSE must be [..., 1] and align with output query axes")

    merged_lse = torch.logaddexp(left_lse.float(), right_lse.float())
    merged_output = (
        left_output.float() * torch.exp(left_lse.float() - merged_lse)
        + right_output.float() * torch.exp(right_lse.float() - merged_lse)
    )
    return merged_output.to(dtype=left_output.dtype), merged_lse


def _merge_attention_output_lse_compiled_impl(
    left_output, left_lse, right_output, right_lse
):
    """Pure out-of-place expression suitable for safe compiler fusion."""

    import torch

    merged_lse = torch.logaddexp(left_lse.float(), right_lse.float())
    merged_output = (
        left_output.float() * torch.exp(left_lse.float() - merged_lse)
        + right_output.float() * torch.exp(right_lse.float() - merged_lse)
    )
    return merged_output.to(dtype=left_output.dtype), merged_lse


def merge_attention_output_lse_compiled(
    left_output, left_lse, right_output, right_lse
):
    """Fuse a Ring merge without input/output storage aliasing.

    The former default copied the fused result back into ``left_output`` and
    ``left_lse`` inside the compiled graph. Inductor did not preserve stable
    cross-process results for that read/write alias. Returning fresh BF16
    output and FP32 LSE buffers keeps graph inputs read-only. The extra BF16
    block is bounded and much smaller than eager mode's multiple output-sized
    FP32 intermediates.
    """

    import torch

    global _COMPILED_MERGE
    if _COMPILED_MERGE is None:
        _COMPILED_MERGE = torch.compile(
            _merge_attention_output_lse_compiled_impl,
            fullgraph=True,
            # Real training batches do not all hit the crop ceiling.  A
            # static graph recompiles for each observed token count and, in
            # combination with checkpoint/autocast state, exhausts Dynamo's
            # cache within a few optimizer steps.
            dynamic=True,
        )
    return _COMPILED_MERGE(
        left_output, left_lse, right_output, right_lse
    )


def _merge_attention_output_lse_fp32_impl(
    left_output, left_lse, right_output, right_lse
):
    """Merge into an FP32 accumulator without an intermediate BF16 round."""

    import torch

    merged_lse = torch.logaddexp(left_lse.float(), right_lse.float())
    merged_output = (
        left_output.float() * torch.exp(left_lse.float() - merged_lse)
        + right_output.float() * torch.exp(right_lse.float() - merged_lse)
    )
    return merged_output, merged_lse


def merge_attention_output_lse_fp32_compiled(
    left_output, left_lse, right_output, right_lse
):
    """Keep Ring output FP32 and defer its only BF16 round to the caller.

    Re-rounding the accumulated output after every rank makes numerical drift
    grow with P. The local output accumulator is only ``N*N_local*C`` rather
    than a replicated full pair tensor, so retaining it in FP32 has bounded
    per-rank cost while preserving the same online-softmax merge order.
    """

    import torch

    global _COMPILED_FP32_MERGE
    if _COMPILED_FP32_MERGE is None:
        _COMPILED_FP32_MERGE = torch.compile(
            _merge_attention_output_lse_fp32_impl,
            fullgraph=True,
            dynamic=True,
        )
    return _COMPILED_FP32_MERGE(
        left_output, left_lse, right_output, right_lse
    )


def _merge_attention_output_lse_inplace_impl(
    left_output, left_lse, right_output, right_lse
):
    """Pure tensor expression compiled into an in-place pointwise merge."""

    import torch

    merged_lse = torch.logaddexp(left_lse.float(), right_lse.float())
    merged_output = (
        left_output.float() * torch.exp(left_lse.float() - merged_lse)
        + right_output.float() * torch.exp(right_lse.float() - merged_lse)
    )
    left_output.copy_(merged_output.to(dtype=left_output.dtype))
    left_lse.copy_(merged_lse)
    return left_output, left_lse


def merge_attention_output_lse_inplace(
    left_output, left_lse, right_output, right_lse
):
    """Experimental in-place merge retained for regression diagnosis.

    PyTorch's eager expression materializes several output-sized FP32
    intermediates.  Compiling this small pointwise graph retains the same
    mathematical merge while writing directly into the left BF16 output and
    FP32 LSE buffers.  The operation is deliberately inference-only because
    mutating saved attention state is incompatible with autograd. It is not
    the Ring default because its read/write alias was not reproducible across
    fresh processes.
    """

    import torch

    if torch.is_grad_enabled() and any(
        tensor.requires_grad
        for tensor in (left_output, left_lse, right_output, right_lse)
    ):
        raise RuntimeError("in-place attention merge is inference-only")
    global _COMPILED_INPLACE_MERGE
    if _COMPILED_INPLACE_MERGE is None:
        _COMPILED_INPLACE_MERGE = torch.compile(
            _merge_attention_output_lse_inplace_impl,
            fullgraph=True,
            dynamic=True,
        )
    return _COMPILED_INPLACE_MERGE(
        left_output, left_lse, right_output, right_lse
    )


def merge_attention_blocks(outputs, lses):
    """Merge a non-empty sequence of blocks in the caller-provided order."""

    if not outputs or len(outputs) != len(lses):
        raise ValueError("outputs and lses must be equally sized and non-empty")
    output, lse = outputs[0], lses[0]
    for next_output, next_lse in zip(outputs[1:], lses[1:]):
        output, lse = merge_attention_output_lse(
            output, lse, next_output, next_lse
        )
    return output, lse
