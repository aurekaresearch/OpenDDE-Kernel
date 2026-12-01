"""Numerical and backend policy shared by local and distributed operators.

This module intentionally has no PyTorch dependency.  It describes an
execution request; backend capability checks decide whether it can be honored.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Backend(str, Enum):
    """Requested implementation family."""

    AUTO = "auto"
    TORCH = "torch"
    CUDA = "cuda"
    BIOIR = "bioir"


class NumericalMode(str, Enum):
    """Numerical contract requested from an implementation."""

    COMPATIBILITY = "compatibility"
    CANONICAL = "canonical"
    FAST = "fast"


class ActivationPolicy(str, Enum):
    """How backward intermediates may be retained."""

    AUTO = "auto"
    SAVE = "save"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class ExecutionPolicy:
    """Immutable operator execution policy.

    Compatibility is the conservative default.  Selecting ``fast`` does not
    silently enable TF32; callers must opt in to both decisions explicitly.
    """

    backend: Backend = Backend.AUTO
    numerical_mode: NumericalMode = NumericalMode.COMPATIBILITY
    allow_tf32: bool = False
    deterministic: bool = True
    workspace_limit_bytes: int | None = None
    activation_policy: ActivationPolicy = ActivationPolicy.AUTO

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", Backend(self.backend))
        object.__setattr__(
            self, "numerical_mode", NumericalMode(self.numerical_mode)
        )
        object.__setattr__(
            self, "activation_policy", ActivationPolicy(self.activation_policy)
        )
        if self.workspace_limit_bytes is not None and self.workspace_limit_bytes < 0:
            raise ValueError("workspace_limit_bytes must be non-negative or None")
