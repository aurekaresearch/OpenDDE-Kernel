"""OpenDDE-Kernel-owned dynamic analytical derivative for BioIR Attention state."""

from __future__ import annotations

import os
from pathlib import Path

from opendde_kernel.ops.cuda_library import load_cuda_library

_LOADED_DUAL_MAINLOOP_LIBRARIES: set[Path] = set()


def _native_backward_operator_name(*, row_atomic: bool = False) -> str:
    """Return the accepted native op or the diagnostic row-atomic baseline."""

    return "backward_row_atomic" if row_atomic else "backward"


def bioir_attention_backward_native(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
    *,
    library_path=None,
):
    """Run the prebuilt native derivative without shape specialization."""

    import torch

    load_cuda_library(library_path)
    operator = getattr(
        torch.ops.lifernel_native_bioir,
        _native_backward_operator_name(),
    )
    return operator(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
    )


def bioir_attention_backward_native_row_atomic(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
    *,
    library_path=None,
):
    """Run the retained row-atomic diagnostic baseline."""

    import torch

    load_cuda_library(library_path)
    operator = getattr(
        torch.ops.lifernel_native_bioir,
        _native_backward_operator_name(row_atomic=True),
    )
    return operator(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
    )


def bioir_attention_backward_dual_mainloop(
    query,
    key,
    value,
    bias,
    mask,
    lse,
    output,
    grad_output,
    scale: float,
    *,
    library_path=None,
):
    """Run the packaged dual-mainloop derivative.

    The default operator is built into OpenDDE-Kernel's product CUDA extension.
    ``library_path`` and ``LIFERNEL_DUAL_MAINLOOP_LIBRARY`` remain supported
    only to reproduce historical research artifacts.
    """

    import torch

    configured = library_path or os.environ.get("LIFERNEL_DUAL_MAINLOOP_LIBRARY")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"dual-mainloop CUDA library not found: {path}")
        if path not in _LOADED_DUAL_MAINLOOP_LIBRARIES:
            torch.ops.load_library(str(path))
            _LOADED_DUAL_MAINLOOP_LIBRARIES.add(path)
    else:
        # The accepted dual-mainloop producer is part of the product CUDA
        # library.  Keeping the explicit research-library override lets old
        # benchmark artifacts remain reproducible without making a second
        # shared object part of the user contract.
        load_cuda_library()
    if not hasattr(torch.ops.lifernel_dual_mainloop, "backward"):
        raise RuntimeError(
            "the installed OpenDDE-Kernel CUDA library does not contain the "
            "native-fast dual-mainloop backward"
        )
    return torch.ops.lifernel_dual_mainloop.backward(
        query,
        key,
        value,
        bias,
        mask,
        lse,
        output,
        grad_output,
        scale,
    )
