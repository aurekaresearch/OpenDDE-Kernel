"""Packaged loader for OpenDDE-Kernel's BF16 D32 pair-bias derivative.

The CUDA companion is built from the BSD-3-Clause FlashAttention v2.7.4
backward pipeline plus OpenDDE-Kernel's pair-bias and fixed-layout integration.
Keeping it in a companion shared object prevents its fast-math compile flags
from changing the numerical contract of the Exact CUDA library.
"""

from __future__ import annotations

import os
from pathlib import Path

_LOADED: set[Path] = set()


def flash_pair_bias_library_path(
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the Fast companion without importing Torch or loading CUDA."""

    if path is None:
        path = os.environ.get("LIFERNEL_FLASH_PAIR_BIAS_LIBRARY")
    if path is None:
        path = (
            Path(__file__).resolve().parents[1]
            / "lib"
            / "lifernel_flash_pair_bias.so"
        )
    return Path(path).expanduser().resolve()


def flash_pair_bias_available(
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Return whether the packaged Fast derivative can be selected."""

    return flash_pair_bias_library_path(path).is_file()


def load_flash_pair_bias_library(
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Load the packaged Fast backward companion exactly once."""

    resolved = flash_pair_bias_library_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            "OpenDDE-Kernel Fast backward library not found at "
            f"{resolved}; install a CUDA wheel containing "
            "lifernel_flash_pair_bias.so or set "
            "LIFERNEL_FLASH_PAIR_BIAS_LIBRARY"
        )
    if resolved not in _LOADED:
        from opendde_kernel.ops.cuda_library import load_torch_library_checked

        load_torch_library_checked(
            resolved, component="Flash pair-bias backward"
        )
        _LOADED.add(resolved)
    return resolved


def flash_pair_bias_backward(
    query,
    key,
    value,
    pair_bias,
    softmax_lse,
    output,
    grad_output,
    softmax_scale: float,
    *,
    saved_probability=None,
    library_path: str | os.PathLike[str] | None = None,
):
    """Run the bounded Fast derivative used by Triangle Attention.

    This is deliberately a narrow product boundary: BF16, head dimension 32,
    first-order gradients. Unsupported domains must fall back through the
    policy layer instead of silently changing numerical behaviour.
    """

    import torch

    load_flash_pair_bias_library(library_path)
    outputs = torch.ops.lifernel_flash_pair_bias.backward(
        query,
        key,
        value,
        pair_bias,
        softmax_lse,
        output,
        grad_output,
        float(softmax_scale),
        None,
        saved_probability,
        None,
    )
    return tuple(outputs[:4])
