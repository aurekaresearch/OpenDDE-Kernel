"""Single-device public operator facade; implementation imports are lazy."""

from opendde_kernel.api import (
    API_VERSION,
    TriangleMultiplicationWeights,
    triangle_multiplicative_update,
    triangle_multiplicative_update_capability,
)

__all__ = (
    "API_VERSION",
    "TriangleMultiplicationWeights",
    "triangle_multiplicative_update",
    "triangle_multiplicative_update_capability",
)
