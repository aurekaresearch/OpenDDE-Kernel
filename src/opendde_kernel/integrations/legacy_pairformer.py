"""Explicit, bounded 6f6a2ca Pairformer-math experiment on the current framework.

This is not an old dependency/runtime restore or a precision qualification.
Preparation context is local; no process environment or global flags are edited.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Mapping

ENVIRONMENT_KEY = "LIFERNEL_PAIRFORMER_COMPAT"
LEGACY_PROFILE = "6f6a2ca"
TEMPLATE_PROFILE = "template-6f6a2ca"
_PREPARING = ContextVar("opendde_pairformer_compat_preparing", default="current")
_ROOTS = ("pairformer_stack", "msa_module", "template_embedder", "layernorm_z_cycle", "layernorm_s")
_OFF = {"", "0", "off", "false", "no"}


def requested_profile(environment: Mapping[str, str], *, task: str | None) -> str:
    value = environment.get(ENVIRONMENT_KEY, "current").strip().lower()
    if value in {"", "off", "current"}:
        return "current"
    if value not in {LEGACY_PROFILE, TEMPLATE_PROFILE}:
        raise ValueError(f"{ENVIRONMENT_KEY} must be current, {LEGACY_PROFILE}, or {TEMPLATE_PROFILE}")
    if task != "inference":
        raise ValueError("6f6a2ca Pairformer compatibility requires explicit inference preparation")
    for key in ("LIFERNEL_SOURCE_NORM", "LIFERNEL_WELFORD512", "LIFERNEL_SOURCE_ATTENTION",
                "LIFERNEL_SOURCE_TEMPLATE_ATTENTION", "LIFERNEL_SOURCE_WARP_SOFTMAX", "LIFERNEL_FP8"):
        if environment.get(key, "0").strip().lower() not in _OFF:
            raise ValueError(f"{key} conflicts with the 6f6a2ca BF16 Pairformer profile")
    if environment.get("LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE", "off").strip().lower() not in {"", "off"}:
        raise ValueError("scoped source attention conflicts with 6f6a2ca Pairformer compatibility")
    if environment.get("LIFERNEL_TRIMUL_MEMBER", "auto").strip().lower() not in {"auto", "fpf-fast"}:
        raise ValueError("6f6a2ca Pairformer compatibility requires the original fast TriMul member")
    if environment.get("LIFERNEL_FAST_LAYERNORM", "1").strip().lower() not in {"1", "on", "true", "yes"}:
        raise ValueError("6f6a2ca Pairformer compatibility requires the original fast row norm")
    if environment.get("OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER", "affine").strip().lower() != "affine":
        raise ValueError("source/strict template TriMul conflicts with the original 6f6a2ca path")
    return value


def validate_runtime_profile(profile: str, runtime_environment: Mapping[str, str], model) -> None:
    """Reject hidden runtime overrides and caller-owned template bindings.

    Some kernels read the live environment rather than prepare's snapshot.
    Validate both without modifying either or removing caller-owned wrappers.
    """
    if profile == "current":
        return
    actual = dict(runtime_environment)
    actual[ENVIRONMENT_KEY] = profile
    requested_profile(actual, task="inference")
    if model.__dict__.get("_opendde_template_trimul_affine_v1") is not None:
        raise ValueError("6f6a2ca Pairformer compatibility requires no existing template TriMul binding")


@contextmanager
def preparation_scope(profile: str):
    token = _PREPARING.set(profile)
    try:
        yield
    finally:
        _PREPARING.reset(token)


def legacy_pairformer_norm(name: str) -> bool:
    profile = _PREPARING.get()
    roots = _ROOTS if profile == LEGACY_PROFILE else ("template_embedder",) if profile == TEMPLATE_PROFILE else ()
    return any(name == root or name.startswith(root + ".") for root in roots)
