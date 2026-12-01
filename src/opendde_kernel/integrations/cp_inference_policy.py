"""Explicit portable CP candidate recipe; baseline is unchanged on import."""
from contextlib import contextmanager
import json
import os

PROFILE = "portable-v1"
SHARED_INPUT_PROFILE = "portable-v2"
DIFFUSION_PROFILE = "portable-v3"
DEFAULTS = {
    "LIFERNEL_COMPONENT_PROFILE": "pairformer",
    "LIFERNEL_FALLBACK_BACKEND": "cueq",
    "LIFERNEL_FLASHPAIRFORMER": "1",
    "LIFERNEL_CP_REPLICATED_INPUT_OWNER": "1",
    "LIFERNEL_CP_INPUT_SOURCE_MEAN": "1",
    "LIFERNEL_CP_SAMPLE_SHARD": "1",
    "LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "1",
    "LIFERNEL_FP8": "0",
}


def resolve(environ):
    name = environ.get("LIFERNEL_CP_INFERENCE_PROFILE", "baseline")
    if name == "baseline":
        return None
    if name not in (PROFILE, SHARED_INPUT_PROFILE, DIFFUSION_PROFILE):
        raise ValueError("unknown CP inference profile")
    if environ.get("LIFERNEL_INFERENCE_BACKEND") != "opendde_kernel":
        raise ValueError("portable CP profile requires the explicit own inference backend")
    try:
        cp = int(environ.get("LIFERNEL_CP_SIZE", "1"))
    except ValueError as exc:
        raise ValueError("CP size must be a positive integer") from exc
    if cp < 1:
        raise ValueError("CP size must be a positive integer")
    if "WORLD_SIZE" in environ and int(environ["WORLD_SIZE"]) != cp:
        raise ValueError("portable CP profile currently requires one CP group and DP1")
    if cp == 1:
        # A CP profile selects a partitioning recipe, not a different P1 backend.
        for key in ("LIFERNEL_CP_SAMPLE_SHARD", "LIFERNEL_CP_REPLICATED_INPUT_OWNER",
                    "LIFERNEL_CP_RELEASE_AFTER_SAMPLING", "LIFERNEL_CP_INPUT_SOURCE_MEAN"):
            if environ.get(key, "0") != "0":
                raise ValueError("portable CP1 cannot select CP-only execution members")
        if environ.get("LIFERNEL_CP_DIFFUSION_MEMBER", "own") != "own":
            raise ValueError("portable CP1 cannot replace the reference single-GPU diffusion member")
        return cp, {}
    values = dict(DEFAULTS)
    if name == DIFFUSION_PROFILE:
        values["LIFERNEL_CP_DIFFUSION_MEMBER"] = "bioir"
    # configure_opendde_environment resolves the task backend before installing
    # its fast mode. An early standalone NUMERICAL_MODE is overwritten by the
    # legacy disabled-launcher config and would then suppress that resolution.
    if cp > 1 and "LIFERNEL_NUMERICAL_MODE" in environ:
        raise ValueError("portable CP profile owns task-mode resolution; unset LIFERNEL_NUMERICAL_MODE")
    for key, expected in values.items():
        if key in environ and environ[key] != expected:
            raise ValueError(f"portable CP profile requires {key}={expected}; select baseline for overrides")
    return cp, values


@contextmanager
def candidate_context():
    selected = resolve(os.environ)
    if selected is None:
        yield
        return
    cp, values = selected
    prior = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    print("LIFERNEL_CP_CANDIDATE_PROFILE=" + json.dumps(
        dict(profile=os.environ["LIFERNEL_CP_INFERENCE_PROFILE"], cp=cp, defaults=values),
        sort_keys=True), flush=True)
    try:
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
