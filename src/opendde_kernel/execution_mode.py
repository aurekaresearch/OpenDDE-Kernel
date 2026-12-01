"""Task-local execution-mode overrides for explicit inference calls."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_EXPLICIT_INFERENCE: ContextVar[bool] = ContextVar(
    "lifernel_explicit_inference", default=False
)
_EXPLICIT_TRAINING: ContextVar[bool] = ContextVar("lifernel_explicit_training", default=False)


def explicit_inference_enabled() -> bool:
    """Return whether the current call explicitly forbids backward state."""

    return _EXPLICIT_INFERENCE.get() and not _EXPLICIT_TRAINING.get()


def explicit_training_enabled() -> bool:
    return _EXPLICIT_TRAINING.get()


def inference_only_module_call(module) -> bool:
    import torch

    return (not explicit_training_enabled() and not torch.is_grad_enabled()
            and (explicit_inference_enabled() or not getattr(module, "training", True)))


@contextmanager
def explicit_training_mode():
    token = _EXPLICIT_TRAINING.set(True)
    try:
        yield
    finally:
        _EXPLICIT_TRAINING.reset(token)


@contextmanager
def explicit_inference_mode():
    """Keep checkpoint no-grad forwards distinct from real inference."""

    token = _EXPLICIT_INFERENCE.set(True)
    try:
        yield
    finally:
        _EXPLICIT_INFERENCE.reset(token)
