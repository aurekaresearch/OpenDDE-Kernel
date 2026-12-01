"""Default-off, context-local MSA core intervention for numerical diagnosis.

This selects an existing slow reference-math member, not a speed optimization.
The environment selector is frozen when the adapter prepares a model. No
process-global environment or callable is changed during a model forward.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Mapping
import os

_ACTIVE_SITE: ContextVar[str | None] = ContextVar("opendde_source_attention_site", default=None)


def research_scope(environment: Mapping[str, str] | None = None) -> str:
    env = os.environ if environment is None else environment
    value = env.get("LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE", "").strip().lower()
    if value in {"", "0", "off"}:
        return ""
    if value != "msa":
        raise ValueError("LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE supports only msa or off")
    if env.get("LIFERNEL_SOURCE_ATTENTION", "0") == "1":
        raise ValueError("MSA-only source attention cannot be combined with global SOURCE_ATTENTION")
    if env.get("LIFERNEL_SOURCE_WARP_SOFTMAX", "0") != "0":
        raise ValueError("MSA source-core diagnosis requires the qualified Torch softmax member")
    return value


def msa_attention_site(site: str) -> bool:
    parts = site.split(".")
    return (len(parts) == 5 and parts[:2] == ["msa_module", "blocks"]
            and parts[2].isdigit() and parts[3] == "pair_stack"
            and parts[4] in {"tri_att_start", "tri_att_end"})


def selected_site(site: str, scope: str) -> bool:
    return scope == "msa" and msa_attention_site(site)


def active_site() -> str | None:
    return _ACTIVE_SITE.get()


@contextmanager
def source_attention_scope(site: str):
    if not msa_attention_site(site):
        raise ValueError(f"not a qualified MSA attention site: {site!r}")
    token = _ACTIVE_SITE.set(site)
    try:
        yield
    finally:
        _ACTIVE_SITE.reset(token)
