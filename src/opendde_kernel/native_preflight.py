"""Fail-fast validation for the native operators selected by OpenDDE.

The acceptance launcher used to discover a missing or wrong shared object
only after model construction (and occasionally after checkpoint loading).
This module validates the exact production namespaces before OpenDDE imports
its runner.  It deliberately distinguishes the production Flash derivative
from the research probe: the two libraries are not interchangeable.
"""

from __future__ import annotations

import os
from pathlib import Path


def _require_ops(namespace: object, names: tuple[str, ...], *, component: str) -> None:
    missing = [name for name in names if not hasattr(namespace, name)]
    if missing:
        raise RuntimeError(
            f"OpenDDE-Kernel native preflight loaded {component}, but it does not "
            "export the required production operators: " + ", ".join(missing)
        )


def _selected_lifernel(task: str) -> bool:
    value = os.environ.get(f"LIFERNEL_{task.upper()}_BACKEND")
    if value is not None:
        return value.strip().lower() in {"lifernel", "opendde_kernel"}
    return os.environ.get("LIFERNEL_BACKEND", "").strip().lower() in {
        "bioir",
        "cuda",
        "lifernel",
        "opendde_kernel",
    }


def validate_selected_native_runtime(task: str) -> None:
    """Load and validate the native contract needed by one selected task."""

    if task not in {"training", "inference"}:
        raise ValueError(f"unknown OpenDDE-Kernel task {task!r}")
    if not _selected_lifernel(task):
        return

    import torch

    from opendde_kernel.ops.cuda_library import load_cuda_library

    core = load_cuda_library()
    _require_ops(
        torch.ops.lifernel,
        (
            "channel_major_layer_norm_forward",
            "pair_transition_packed_swiglu",
            "softmax_backward_fused",
        ),
        component=f"CUDA core {core}",
    )

    projection_path = os.environ.get("LIFERNEL_BIOIR_QKV_LIBRARY")
    if projection_path:
        from opendde_kernel.ops.head_major_projection import _load_library

        _load_library()
        _require_ops(
            torch.ops.lifernel_head_major_projection,
            ("project_wide_bioir_qkv_bf16",),
            component=f"head-major projection {Path(projection_path).resolve()}",
        )

    # Native training backward is a production operator.  Validate its own
    # namespace rather than accidentally accepting the similarly shaped
    # research probe library.
    backward_engine = os.environ.get(
        "LIFERNEL_BIOIR_BACKWARD_ENGINE", "auto"
    ).strip().lower()
    production_flash = os.environ.get("LIFERNEL_FLASH_PAIR_BIAS_LIBRARY")
    if task == "training" and backward_engine in {"auto", "native"}:
        from opendde_kernel.ops.flash_pair_bias_backward import (
            load_flash_pair_bias_library,
        )

        flash = load_flash_pair_bias_library(production_flash)
        _require_ops(
            torch.ops.lifernel_flash_pair_bias,
            ("backward",),
            component=f"Flash pair-bias backward {flash}",
        )

    research_flash = os.environ.get("LIFERNEL_RESEARCH_FLASH_BACKWARD_LIBRARY")
    if research_flash:
        resolved_research = Path(research_flash).expanduser().resolve()
        if production_flash and resolved_research == Path(
            production_flash
        ).expanduser().resolve():
            raise RuntimeError(
                "LIFERNEL_RESEARCH_FLASH_BACKWARD_LIBRARY points at the "
                "production Flash library. Unset the research override or "
                "provide a library exporting lifernel_flash_pair_bias_probe.backward."
            )
        torch.ops.load_library(str(resolved_research))
        _require_ops(
            torch.ops.lifernel_flash_pair_bias_probe,
            ("backward",),
            component=f"research Flash backward {resolved_research}",
        )

    os.environ["LIFERNEL_NATIVE_PREFLIGHT"] = "passed"
    print(
        "OpenDDE-Kernel native preflight passed: "
        f"task={task}, core={core}, "
        f"projection={'enabled' if projection_path else 'disabled'}, "
        f"production_flash={'required' if task == 'training' and backward_engine in {'auto', 'native'} else 'not-required'}, "
        f"research_probe={'enabled' if research_flash else 'disabled'}",
        flush=True,
    )
