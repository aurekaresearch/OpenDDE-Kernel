"""Evidence-gated routing for the public ``mode='optimal'`` API.

The first policy is intentionally static.  Online autotuning would add startup
latency and, more importantly, could select a numerically unqualified kernel.
Each route therefore names the evidence boundary it is based on.  Performance
work can update this table only after the corresponding E2E gate is recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimalTaskRoute:
    """One task-wide route selected by an Optimal policy."""

    task: str
    backend: str
    scope: str
    evidence: str


@dataclass(frozen=True)
class OptimalPlan:
    """Auditable OpenDDE routing decision made before model construction."""

    policy: str
    inference: OptimalTaskRoute
    training: OptimalTaskRoute
    profile: str | None = None
    fallback_backend: str | None = None


_POLICY = "opendde-dd23-optimal-v3"


def plan_opendde_optimal(
    *,
    cp_size: int | None,
    module_available: Callable[[str], bool],
) -> OptimalPlan:
    """Return the fastest *qualified* route for the frozen OpenDDE contract.

    P1 deliberately uses different *qualified* task routes.  Full BioIR is the
    fastest measured inference route, while OpenDDE-Kernel's SM80 Pairformer forward
    and backward are faster than cuEq for real crop-384 training.  OpenDDE-Kernel
    remains the owner of CP because third-party task-wide routes do not provide
    its 1xP model sharding.
    """

    cueq = module_available("cuequivariance_torch")
    # BioIR 0.1.0's CUDA-graph runtime imports ``lru.LRU`` even though the
    # published wheel does not declare lru-dict.  Require the complete import
    # contract so failed delegates cannot make Torch fallback look like a
    # successful BioIR benchmark.
    bioir = module_available("bionemo_ir") and module_available("lru")
    if (cp_size or 1) > 1:
        fallback = "cueq" if cueq else "torch"
        return OptimalPlan(
            policy=_POLICY,
            inference=OptimalTaskRoute(
                task="inference",
                backend="opendde_kernel",
                scope="pairformer+cp",
                evidence="static P2/P4 five-step capacity gate",
            ),
            training=OptimalTaskRoute(
                task="training",
                backend="opendde_kernel",
                scope="pairformer+cp",
                evidence="static P2/P4 five-step gradient-lifecycle gate",
            ),
            profile="pairformer",
            fallback_backend=fallback,
        )

    if cueq:
        inference_backend = "opendde_kernel" if bioir else "cueq"
        return OptimalPlan(
            policy=_POLICY,
            inference=OptimalTaskRoute(
                task="inference",
                backend=inference_backend,
                scope=("pairformer-native+bioir-aux" if bioir else "e2e"),
                evidence=(
                    "N224/505/716 real-input hybrid E2E gate"
                    if inference_backend == "opendde_kernel"
                    else "N1200 cycle-3 cuEq E2E reference"
                ),
            ),
            training=OptimalTaskRoute(
                task="training",
                backend="opendde_kernel",
                scope="pairformer-native-p1",
                evidence="crop384 real-data forward/backward gate",
            ),
            profile="pairformer",
            fallback_backend="cueq",
        )

    inference_backend = "bioir" if bioir else "torch"
    training_backend = "torch"
    return OptimalPlan(
        policy=_POLICY,
        inference=OptimalTaskRoute(
            task="inference",
            backend=inference_backend,
            scope="e2e",
            evidence=(
                "BioIR P1 reference"
                if inference_backend == "bioir"
                else "cuEq P1 reference"
                if inference_backend == "cueq"
                else "Torch compatibility fallback"
            ),
        ),
        training=OptimalTaskRoute(
            task="training",
            backend=training_backend,
            scope="e2e",
            evidence=(
                "cuEq P1 five-step E2E reference"
                if training_backend == "cueq"
                else "Torch compatibility fallback"
            ),
        ),
    )
