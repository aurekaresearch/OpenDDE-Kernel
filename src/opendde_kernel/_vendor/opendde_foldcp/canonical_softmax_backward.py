"""CUDA replay of PyTorch's regular softmax backward reduction topology."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _extension():
    # Keep the optional CUDA/JIT toolchain out of CPU-only import paths. Some
    # deployment and CI environments intentionally omit setuptools and ninja.
    from torch.utils.cpp_extension import load

    kernel_dir = Path(__file__).with_name("kernel")
    return load(
        name="opendde_foldcp_canonical_softmax_backward",
        sources=[
            str(kernel_dir / "canonical_softmax_backward.cpp"),
            str(kernel_dir / "canonical_softmax_backward_cuda.cu"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        # PyTorch's native softmax is not built with --use_fast_math. Matching
        # its arithmetic contract is required for bytewise CP parity.
        extra_cuda_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )

def canonical_softmax_backward(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    *,
    outer_dim: int,
    original_outer_size: int,
    global_outer_start: int,
) -> torch.Tensor:
    """Return softmax dScores with the corresponding P=1 row alignment.

    PyTorch's regular CUDA softmax backward changes its reduction prologue
    according to each row pointer's 16-byte alignment. A CP shard starts at a
    fresh allocation, so the same global row can otherwise use a different
    summation order. This kernel maps every local row back to its P=1 global
    row before selecting that prologue.
    """

    if grad_output.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("canonical softmax backward supports BF16 and FP32")
    if grad_output.shape != output.shape:
        raise ValueError("grad_output and output must have identical shapes")
    if output.shape[-1] <= 1024:
        raise ValueError("regular softmax backward requires a last dimension > 1024")
    outer_dim = outer_dim if outer_dim >= 0 else output.ndim + outer_dim
    suffix_rows = 1
    for size in output.shape[outer_dim + 1 : -1]:
        suffix_rows *= size
    local_outer_size = output.shape[outer_dim]
    # Native ``softmax_backward_cuda_out`` first materializes this product in
    # the output dtype. The BF16 store/reload rounding is part of its exact
    # arithmetic contract and cannot be fused into the reduction.
    product = grad_output * output
    return _extension().canonical_softmax_backward(
        product.contiguous(),
        output.contiguous(),
        int(original_outer_size),
        int(global_outer_start),
        int(local_outer_size),
        int(suffix_rows),
    )
