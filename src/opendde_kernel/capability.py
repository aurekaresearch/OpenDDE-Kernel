"""Structured backend capability results."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Capability:
    """Explain whether and how an operator request can run.

    Unsupported configurations carry a reason instead of being silently
    redirected to a numerically different implementation.
    """

    supported: bool
    backend: str
    reason: str = ""
    workspace_bytes: int = 0
    output_layout: tuple[int, ...] | None = None
    output_strides: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.workspace_bytes < 0:
            raise ValueError("workspace_bytes must be non-negative")
        if self.supported and not self.backend:
            raise ValueError("a supported capability must name its backend")
        if not self.supported and not self.reason:
            raise ValueError("an unsupported capability must explain why")
