"""Opt-in model adapters; none are imported or registered globally."""

from opendde_kernel.integrations.base import (
    ADAPTER_API_VERSION,
    AdapterMetadata,
    AdapterRegistry,
    ModelAdapter,
)

__all__ = (
    "ADAPTER_API_VERSION",
    "AdapterMetadata",
    "AdapterRegistry",
    "ModelAdapter",
)

