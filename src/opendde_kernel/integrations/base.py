"""Model-adapter protocol and instance-owned registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from opendde_kernel.parallel import ResourcePlan


ADAPTER_API_VERSION = 1


@dataclass(frozen=True)
class AdapterMetadata:
    adapter_id: str
    api_version: int = ADAPTER_API_VERSION
    model_family: str = ""

    def __post_init__(self) -> None:
        if not self.adapter_id:
            raise ValueError("adapter_id must not be empty")
        if self.api_version != ADAPTER_API_VERSION:
            raise ValueError(
                f"unsupported adapter API {self.api_version}; "
                f"expected {ADAPTER_API_VERSION}"
            )


@runtime_checkable
class ModelAdapter(Protocol):
    """Minimal protocol for preparing one caller-owned model instance."""

    @property
    def metadata(self) -> AdapterMetadata: ...

    def can_handle(self, model: Any) -> bool: ...

    def prepare(self, model: Any, plan: ResourcePlan) -> Any: ...


class AdapterRegistry:
    """An explicit registry; no import-time global monkey-patching."""

    def __init__(self) -> None:
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, adapter: ModelAdapter) -> None:
        if not isinstance(adapter, ModelAdapter):
            raise TypeError("adapter does not implement the ModelAdapter protocol")
        adapter_id = adapter.metadata.adapter_id
        if adapter_id in self._adapters:
            raise ValueError(f"adapter already registered: {adapter_id}")
        self._adapters[adapter_id] = adapter

    def get(self, adapter_id: str) -> ModelAdapter:
        try:
            return self._adapters[adapter_id]
        except KeyError as exc:
            raise LookupError(f"unknown adapter: {adapter_id}") from exc

    def select(self, model: Any, adapter_id: str | None = None) -> ModelAdapter:
        if adapter_id is not None:
            adapter = self.get(adapter_id)
            if not adapter.can_handle(model):
                raise TypeError(f"adapter {adapter_id!r} cannot handle this model")
            return adapter
        matches = [adapter for adapter in self._adapters.values() if adapter.can_handle(model)]
        if not matches:
            raise LookupError("no registered adapter can handle this model")
        if len(matches) > 1:
            ids = ", ".join(sorted(adapter.metadata.adapter_id for adapter in matches))
            raise LookupError(f"multiple adapters match; select one explicitly: {ids}")
        return matches[0]

    @property
    def adapter_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))
