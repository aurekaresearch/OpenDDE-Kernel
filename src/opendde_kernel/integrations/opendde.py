"""Unified OpenDDE launcher for inference and training.

The first original OpenDDE argument selects the task automatically: ``pred``
uses batch inference; every other argument sequence uses the training runner.
This keeps the model source and all following OpenDDE arguments unchanged.
"""

from __future__ import annotations

import os
import sys

from opendde_kernel.integrations.opendde_config import (
    configure_opendde_environment,
    selected_task_backend,
)


def infer_task(argv: list[str] | None = None) -> str:
    args = sys.argv[1:] if argv is None else argv
    override = os.environ.get("LIFERNEL_OPENDDE_TASK")
    if override:
        normalized = override.strip().lower()
        if normalized not in {"inference", "training"}:
            raise ValueError(
                "LIFERNEL_OPENDDE_TASK must be inference or training; "
                f"got {override!r}"
            )
        return normalized
    return "inference" if args and args[0] == "pred" else "training"


def _enable_optimal_launcher_route() -> None:
    """Resolve ``optimal`` inside the final worker environment.

    Bare environment parsing intentionally cannot guess which optional
    packages are importable.  The optional OpenDDE-Kernel launcher can, so make it
    equivalent to calling the public API before OpenDDE constructs its model.
    """

    if os.environ.get("LIFERNEL_MODE", "").strip().lower() != "optimal":
        return
    # Explicit task selection is authoritative. enable(mode="optimal") owns
    # both task selectors and would overwrite a cuEq/Torch control with the
    # planner's OpenDDE-Kernel route. The environment-only task dispatcher
    # below already resolves explicit providers without activating a planner.
    if selected_task_backend(infer_task()) is not None:
        return
    from opendde_kernel.activation import activation_state, enable

    if activation_state().enabled:
        return
    cp_text = os.environ.get("LIFERNEL_CP_SIZE")
    enable(
        mode="optimal",
        cp_size=int(cp_text) if cp_text not in {None, ""} else None,
    )


def main() -> None:
    task = infer_task()
    _enable_optimal_launcher_route()
    configure_opendde_environment(task)
    if task == "inference":
        from opendde_kernel.integrations.opendde_runner import run
    else:
        from opendde_kernel.integrations.opendde_train_runner import run
    run()


if __name__ == "__main__":
    main()
