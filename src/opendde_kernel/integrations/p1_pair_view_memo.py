"""Opt-in, source-bound memo for the FP32-normalized diffusion pair view."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import inspect
from pathlib import Path
import sys
from types import MethodType
from typing import Any

_DIFFUSION_SHA = "b018278a16aac3f88126fa6786fb162963cd30ee0bfd620c91e7fcba41c6fa2f"
_SAMPLER_SHAS = {
    "75d5457879236f222f0829852b1da0def44df624a6c68e37c67a858a530001bb",
    "8bf5810b444832a6b8e7885fa1ecef3ffec34ff612c383e23c6cc17b62063a5c",
}
_NORMALIZE_LINE = "z = self.normalize(z_pair.to(dtype=torch.float32))"


def _source_binding(method: Any, owner: Any, name: str, allowed: set[str]) -> bool:
    if type(method) is not MethodType or method.__self__ is not owner:
        return False
    fn = method.__func__
    if fn.__name__ != name or fn.__code__.co_name != name or hasattr(fn, "__wrapped__"):
        return False
    try:
        path = Path(fn.__code__.co_filename).resolve(strict=True)
        return (Path(fn.__globals__["__file__"]).resolve(strict=True) == path
                and hashlib.sha256(path.read_bytes()).hexdigest() in allowed)
    except (OSError, KeyError, TypeError):
        return False


def _signature(tensor: Any) -> tuple | None:
    try:
        version = tensor._version
    except RuntimeError as exc:
        if "Inference tensors do not track version counter" not in str(exc):
            raise
        return None
    return (tensor.data_ptr(), version, tuple(tensor.shape), tuple(tensor.stride()),
            tensor.storage_offset(), tensor.dtype, tensor.device)


@dataclass
class _Scope:
    entry: tuple | None = None


class P1PairViewMemo:
    """Only the exact source callsite may derive a cache key from pre-cast pair_z."""

    def __init__(self, model: Any, diffusion: Any, normalizer: Any, code: Any,
                 line: int, max_tokens: int, torch: Any) -> None:
        self.model = model
        self.diffusion = diffusion
        self.normalizer = normalizer
        self.code = code
        self.line = line
        self.max_tokens = max_tokens
        self.torch = torch
        self.scope = ContextVar("lifernel_p1_pair_view", default=None)
        self.stats = dict(scopes=0, builds=0, hits=0, closed=0)
        self.original_instance = model.__dict__.get("sample_diffusion")
        self.original = model.sample_diffusion
        self.binding = None

    @classmethod
    def install(cls, model: Any, max_tokens: int, torch: Any) -> P1PairViewMemo | None:
        diffusion = getattr(model, "diffusion_module", None)
        normalizer = getattr(diffusion, "normalize", None)
        fwd = getattr(diffusion, "f_forward", None)
        sample = getattr(model, "sample_diffusion", None)
        if (normalizer is None or not _source_binding(fwd, diffusion, "f_forward", {_DIFFUSION_SHA})
                or not _source_binding(sample, model, "sample_diffusion", _SAMPLER_SHAS)):
            return None
        try:
            lines, start = inspect.getsourcelines(fwd.__func__)
        except (OSError, TypeError):
            return None
        matches = [start + i for i, line in enumerate(lines) if line.strip() == _NORMALIZE_LINE]
        if len(matches) != 1:
            return None
        instance = cls(model, diffusion, normalizer, fwd.__func__.__code__, matches[0], max_tokens, torch)
        instance.bind()
        return instance

    def bind(self) -> None:
        from opendde_kernel.execution_mode import inference_only_module_call

        @wraps(self.original)
        def sample(owner: Any, *args: Any, **kwargs: Any) -> Any:
            active = owner is self.model and inference_only_module_call(owner)
            scope = _Scope() if active else None
            token = self.scope.set(scope)
            if scope is not None:
                self.stats["scopes"] += 1
            try:
                return self.original(*args, **kwargs)
            finally:
                if scope is not None:
                    scope.entry = None
                    self.stats["closed"] += 1
                self.scope.reset(token)

        self.binding = MethodType(sample, self.model)
        self.model.sample_diffusion = self.binding

    def restore(self) -> None:
        if self.model.__dict__.get("sample_diffusion") is not self.binding:
            return
        if self.original_instance is None:
            delattr(self.model, "sample_diffusion")
        else:
            self.model.sample_diffusion = self.original_instance

    def _source_pair(self) -> Any:
        frame = sys._getframe(1)
        # Skip Python/Torch call wrappers; do not retain any frame or locals.
        for _ in range(8):
            if frame is None:
                break
            if frame.f_code is self.code:
                if frame.f_lineno == self.line and frame.f_locals.get("self") is self.diffusion:
                    return frame.f_locals.get("z_pair")
                return None
            frame = frame.f_back
        return None

    def lookup_or_compute(self, normalizer: Any, x: Any, original_norm: Any) -> Any:
        scope = self.scope.get()
        if (scope is None or normalizer is not self.normalizer or normalizer.training
                or normalizer._forward_hooks or normalizer._forward_pre_hooks
                or self.torch.is_grad_enabled() or x.dtype != self.torch.float32):
            return None
        pair = self._source_pair()
        if (pair is None or not pair.is_cuda or pair.dtype != self.torch.bfloat16
                or pair.ndim != 3 or not 0 < pair.shape[0] == pair.shape[1] <= self.max_tokens
                or tuple(x.shape) != tuple(pair.shape) or x.device != pair.device):
            return None
        refs = (pair, *normalizer.parameters(), *normalizer.buffers())
        signatures = tuple(_signature(t) for t in refs)
        if any(s is None for s in signatures):
            scope.entry = None
            return None
        key = (original_norm, normalizer.eps, signatures,
               self.torch.is_autocast_enabled("cuda"), self.torch.get_autocast_dtype("cuda"))
        if scope.entry is not None:
            old_key, old_refs, value, signature = scope.entry
            if (key == old_key and len(refs) == len(old_refs)
                    and all(a is b for a, b in zip(refs, old_refs))
                    and _signature(value) == signature):
                self.stats["hits"] += 1
                return value
            scope.entry = None
        # Identical layout to the existing inference normalizer wrapper.
        value = original_norm(x).permute(2, 0, 1).contiguous().permute(1, 2, 0)
        self.stats["builds"] += 1
        signature = _signature(value)
        if signature is not None:
            scope.entry = (key, refs, value, signature)
        return value
