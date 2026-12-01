"""Architecture-aware kernel dispatch for OpenDDE-Kernel.

    from opendde_kernel import arch
    prof = arch.profile()                       # DeviceProfile of the current GPU (cc, SMs, shared memory, Triton/Gluon)
    fam = arch.family("flashpairformer")        # a KernelFamily: members by architecture, resolved once per device
    name, impl = fam.member()                   # e.g. ("sm90", <module triattn_sm90>)
    print(arch.report())                        # every family: member, reason, tiles, numerics, rejected alternatives

Three layers, each with one job:

* :mod:`arch.device` -- :class:`DeviceProfile`: what a kernel may decide on (compute capability, SM count, shared memory per block
  and per SM, registers, L2, software: Triton version, Gluon).  Memory decisions derive from the measured properties, never from a
  name, so an unseen part is handled by the same rules.
* :mod:`arch.family` -- :class:`KernelFamily` / :class:`Member`: one operator contract, several implementations declared with a
  support predicate, a priority and a numerics contract; resolution with build-failure fallback, an environment override per
  family, run-time plug-in registration and a report that names the member and every rejected alternative.
* :mod:`arch.tuning` -- :class:`TuningTable` / :class:`Autotuner`: per-architecture configurations with provenance, a
  shared-memory fit check with a safe fallback, an environment override per stage, and an opt-in on-device sweep whose winners
  persist per device (``LIFERNEL_TUNE=off|cache|sweep``).

Importing :mod:`opendde_kernel.arch` does not load PyTorch; the first resolution does.
"""
from opendde_kernel.arch.device import DeviceProfile, all_profiles, device_index, profile
from opendde_kernel.arch.family import (
    ALWAYS,
    KernelFamily,
    Member,
    Predicate,
    Resolved,
    Unsupported,
    cc_at_least,
    cc_is,
    families,
    fp8_requested,
    family,
    needs_gluon,
    needs_triton,
    register_family,
    reset_all,
)
from opendde_kernel.arch.tuning import AUTOTUNER, Autotuner, TuningTable, parse_override, tune_mode


IMPORT_ERRORS: dict[str, str] = {}


def load_builtin_families() -> dict[str, str]:
    """Import the operator modules that register the built-in families (idempotent).  A module that cannot import on this host
    has no family to report; its error is kept in :data:`IMPORT_ERRORS` and shown by :func:`report` instead of being swallowed."""
    import importlib

    for module in ("opendde_kernel.ops.flashpairformer_attention", "opendde_kernel.ops.pair_transition",
                   "opendde_kernel.ops.layout_resident_trimul", "opendde_kernel.ops.local_pair_bias_attention",
                   "opendde_kernel.ops.diffusion_block_elementwise"):
        try:
            importlib.import_module(module)
            IMPORT_ERRORS.pop(module, None)
        except Exception as error:  # noqa: BLE001
            IMPORT_ERRORS[module] = f"{type(error).__name__}: {str(error)[:200]}"
    return dict(IMPORT_ERRORS)


def report(device=None) -> dict:
    """``{family: report}`` for ``device`` plus the device profile summary (used by the runner report and ``python -m opendde_kernel.arch``)."""
    load_builtin_families()
    prof = profile(device)
    out = {"device": prof.summary() if prof is not None else "no CUDA device", "tune_mode": tune_mode(), "families": {},
           "import_errors": dict(IMPORT_ERRORS)}
    for fam in families():
        out["families"][fam.name] = fam.report(device)
    return out


def report_lines(device=None) -> list[str]:
    rep = report(device)
    lines = [f"device: {rep['device']}", f"tuning: LIFERNEL_TUNE={rep['tune_mode']}"]
    for module, error in rep["import_errors"].items():
        lines.append(f"{module}: not importable ({error})")
    for name, r in rep["families"].items():
        line = f"{name}: member={r['member']} numerics={r['numerics']} ({r['reason']})"
        if r.get("tiles") is not None:
            line += f" tiles={r['tiles']}"
        lines.append(line)
    return lines


__all__ = [
    "ALWAYS", "AUTOTUNER", "Autotuner", "DeviceProfile", "KernelFamily", "Member", "Predicate", "Resolved", "TuningTable",
    "Unsupported", "all_profiles", "cc_at_least", "cc_is", "device_index", "families", "family", "load_builtin_families",
    "needs_gluon", "needs_triton", "parse_override", "profile", "register_family", "report", "report_lines", "reset_all", "tune_mode",
]
