"""Opt-in research policy shared by the three single-GPU runtimes."""

from __future__ import annotations

from dataclasses import dataclass


H20_MEDIUM_SHA = "4bc2de3a7f4341e09686b0144c44b4953f8ecf71b1e2181c371d4ca9cc8bc6bd"
PRO_LONG_SHA = "672d92ec37095983e3bab733a4a9c26ee01ccc3484e11524c2461104c59b47ad"
PRO_PROJECTION_ROWS = frozenset((524288, 417945))
PRO_PROJECTION_TILE = dict(BM=128, BN=256, BK=64, num_warps=8, num_stages=2)


@dataclass(frozen=True)
class ConvergedPlan:
    requested: str
    backend: str
    cc: tuple[int, int] | None
    route: str
    fixture_sha: str | None = None
    experimental_fixture_profiles: bool = False


def choose_plan(*, backend: str, cc: tuple[int, int] | None, devices: int,
                world_size: int, cp_size: int, dtype: str | None, samples: int | None,
                seed: int | None, fixture_sha: str | None,
                enable_startup_threads: bool, fp8: bool,
                experimental_fixture_profiles: bool = False) -> ConvergedPlan:
    """Select route-specific additions, not whether all own acceleration is enabled.

    The runner still applies ordinary own-backend defaults (including
    FlashPairformer and diffusion fusion) on ``original-protocol``. Fixed
    fixture/seed repair profiles require an explicit experimental opt-in and
    remain restricted to their single-sample batch. General device routes do
    not change when a particular fixture hash or seed is encountered.
    """
    def result(route, selected=backend):
        return ConvergedPlan(backend, selected, cc, route, fixture_sha,
                             experimental_fixture_profiles)

    if backend != "opendde_kernel":
        return result("explicit-control")
    if devices != 1 or world_size != 1 or cp_size != 1:
        return result("original-topology")
    if dtype != "bf16" or fp8:
        return result("original-protocol")
    if samples not in (1, 5):
        return result("original-protocol")
    if cc == (8, 0):
        return result("sm80-startup" if enable_startup_threads else "sm80")
    if cc == (9, 0):
        if experimental_fixture_profiles and samples == 1 and fixture_sha == H20_MEDIUM_SHA and seed == 101:
            return result("sm90-medium")
        return result("sm90")
    if cc == (12, 0):
        if experimental_fixture_profiles and samples == 1 and fixture_sha == PRO_LONG_SHA and seed == 101:
            return result("sm120-long")
        return result("sm120")
    return result("torch-unsupported-device", "torch")
