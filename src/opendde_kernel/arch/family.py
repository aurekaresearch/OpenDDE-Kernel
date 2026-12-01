"""Kernel families and their architecture members.

A *kernel family* is one operator contract (triangle attention, local pair-bias attention, ...) with several *members*: a native
CUDA extension built for one compute capability, a Gluon kernel for Hopper, a portable Triton kernel, a PyTorch reference.  The
family resolves the member for a device once, from a declarative description of each member::

    Member("sm90", load=lambda: triattn_sm90, supports=cc_is((9, 0)) & needs_gluon(), priority=20, numerics="class")

* ``supports(profile)`` returns ``None`` when the member can serve the device, else the reason it cannot (string); predicates compose
  with ``&``.
* ``priority``: among supported members the highest wins; a member whose ``load()`` raises (no nvcc, ABI mismatch, missing Triton
  feature) is skipped with its error recorded and the next one is tried, so a build failure never changes the operator's result
  silently -- ``report()`` names the member and every rejected alternative.
* ``numerics`` documents the contract against the reference member: ``bitwise`` (same bits), ``class`` (same rounding class,
  e.g. bf16 ulp), ``approx`` (documented tolerance).  It is information for the report and for the autotuner (which only sweeps
  members whose result does not depend on the tile), never a hidden switch.
* ``LIFERNEL_<FAMILY>_MEMBER=<name>`` forces a member (``auto`` = resolve); an unsupported forced member raises with the reason.
* ``register(Member(...))`` adds a plug-in member at run time (a vendor package shipping an sm_100 kernel); it takes part in the
  same resolution and the cache is cleared.

Importing this module does not load PyTorch; resolution does.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple

from opendde_kernel.arch.device import DeviceProfile, device_index, profile


class Unsupported(NotImplementedError):
    """Typed refusal: the input or device is outside what a member serves (raised before any work)."""


# ---------------------------------------------------------------------------------------------------------------------------
# support predicates: DeviceProfile -> None (supported) | str (reason)
# ---------------------------------------------------------------------------------------------------------------------------
class Predicate:
    def __init__(self, fn: Callable[[DeviceProfile], str | None], text: str):
        self._fn, self.text = fn, text

    def __call__(self, prof: DeviceProfile) -> str | None:
        return self._fn(prof)

    def __and__(self, other: "Predicate") -> "Predicate":
        return Predicate(lambda p: self(p) or other(p), f"{self.text} and {other.text}")

    def __repr__(self) -> str:
        return self.text


def cc_is(*ccs: tuple[int, int]) -> Predicate:
    ccs = tuple(tuple(int(x) for x in cc) for cc in ccs)
    text = "/".join(f"{a}.{b}" for a, b in ccs)
    return Predicate(lambda p: None if p.cc in ccs else f"built for {text} only (this device is compute capability {p.cc[0]}.{p.cc[1]})",
                     f"cc in {{{text}}}")


def cc_at_least(cc: tuple[int, int], why: str = "") -> Predicate:
    cc = tuple(int(x) for x in cc)
    return Predicate(lambda p: None if p.cc >= cc else f"compute capability {p.cc[0]}.{p.cc[1]} < {cc[0]}.{cc[1]}" + (f" ({why})" if why else ""),
                     f"cc >= {cc[0]}.{cc[1]}")


def needs_triton(minimum: tuple[int, ...] = (3, 0)) -> Predicate:
    def check(p: DeviceProfile) -> str | None:
        v = p.triton_version
        if v is None:
            return "Triton is not installed"
        if tuple(v) < tuple(minimum):
            return f"Triton {'.'.join(map(str, v))} < {'.'.join(map(str, minimum))}"
        return None

    return Predicate(check, f"triton >= {'.'.join(map(str, minimum))}")


def needs_gluon() -> Predicate:
    return Predicate(lambda p: None if p.has_gluon else "triton.experimental.gluon is unavailable", "gluon")


ALWAYS = Predicate(lambda p: None, "any CUDA device")


def fp8_requested(family: str) -> bool:
    """The opt-in switch of the fp8 members: ``LIFERNEL_FP8=1`` (every family) or a comma list of family names
    (``LIFERNEL_FP8=pair_transition,trimul``).  Unset / 0 / off: no fp8 member is ever selected."""
    value = os.environ.get("LIFERNEL_FP8", "").strip().lower()
    if value in ("", "0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes", "all"):
        return True
    return family in {v.strip() for v in value.split(",")}


# ---------------------------------------------------------------------------------------------------------------------------
# members and families
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class Member:
    name: str
    load: Callable[[], Any]                              # -> implementation (module or callable); may raise
    supports: Predicate = ALWAYS
    priority: int = 0                                    # highest supported member wins
    requested: Callable[[], bool] | None = None          # an opt-in member: serves (by priority, unbenched) only while requested() is True
    numerics: str = "class"                              # bitwise | class | approx | reference
    tunable: bool = False                                # its tiles may be chosen by the autotuner without changing the result class
    bench: Callable[[Any, Any], float] | None = None     # bench(impl, device) -> ms on a representative problem (families with choose="bench")
    warm: Callable[[Any, Any], None] | None = None       # warm(impl, device): compile / build ahead of the first timed call
    describe: Callable[[Any, DeviceProfile], Any] | None = None   # describe(impl, profile) -> tiles / geometry for reports
    note: str = ""                                       # how the report names it ("native member", "registered member", ...)

    def __post_init__(self) -> None:
        if self.numerics not in {"bitwise", "class", "approx", "reference"}:
            raise ValueError(f"member {self.name}: numerics must be bitwise | class | approx | reference")


class Resolved(NamedTuple):
    name: str | None
    impl: Any
    reason: str
    rejected: tuple[tuple[str, str], ...]     # (member, why it was not taken), in priority order

    @property
    def available(self) -> bool:
        return self.impl is not None


class KernelFamily:
    """One operator contract with architecture members; see the module docstring."""

    def __init__(self, name: str, members: list[Member] | None = None, *, env: str | None = None, description: str = "",
                 minimum: Predicate | None = None, choose: str = "priority"):
        if choose not in {"priority", "bench"}:
            raise ValueError("choose must be 'priority' or 'bench'")
        self.name = name
        self.description = description
        self.env = env or f"LIFERNEL_{name.upper().replace('-', '_')}_MEMBER"
        self.minimum = minimum                       # a device failing this has no member at all (not even a plug-in)
        self.choose = choose                         # "bench": among equal-numerics supported members, the fastest measured on this device
        self._members: dict[str, Member] = {}
        self._cache: dict[tuple[int, tuple[int, int]], Resolved] = {}
        for m in members or ():
            self.register(m)

    # registration --------------------------------------------------------------------------------------------------------
    def register(self, member: Member) -> None:
        """Add or replace a member (plug-ins included); the resolution cache is cleared."""
        self._members[member.name] = member
        self._cache.clear()

    def unregister(self, name: str) -> None:
        self._members.pop(name, None)
        self._cache.clear()

    def members(self) -> list[Member]:
        return sorted(self._members.values(), key=lambda m: -m.priority)

    def member_names(self) -> list[str]:
        return [m.name for m in self.members()]

    def reset(self) -> None:
        self._cache.clear()

    # resolution ----------------------------------------------------------------------------------------------------------
    def forced(self) -> str:
        value = os.environ.get(self.env, "auto").strip().lower()
        if value not in {"auto", *self._members}:
            raise ValueError(f"{self.env} must be auto or one of {sorted(self._members)}; got {value!r}")
        return value

    def resolve(self, device=None) -> Resolved:
        """The member serving ``device`` (default: the current CUDA device); cached per (device index, cc)."""
        prof = profile(device)
        if prof is None:
            return Resolved(None, None, "no CUDA device", ())
        key = (prof.index, prof.cc)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        result = self._resolve(prof)
        self._cache[key] = result
        return result

    def _resolve(self, prof: DeviceProfile) -> Resolved:
        if self.minimum is not None:
            why = self.minimum(prof)
            if why:
                return Resolved(None, None, why, ())
        forced = self.forced()
        rejected: list[tuple[str, str]] = []
        if forced != "auto":
            m = self._members[forced]
            why = m.supports(prof)
            if why:
                raise RuntimeError(f"{self.env}={forced} on {prof.name} (cc {prof.cc[0]}.{prof.cc[1]}): {why}")
            return Resolved(m.name, m.load(), f"forced by {self.env}", ())
        for m in self.members():                     # opt-in members (another numerics class, e.g. fp8) serve only when asked for
            if m.requested is None or not m.requested():
                continue
            why = m.supports(prof)
            if why:
                rejected.append((m.name, why))
                continue
            try:
                return Resolved(m.name, m.load(), f"opt-in member requested ({m.note or m.name}; numerics {m.numerics})", tuple(rejected))
            except Exception as error:  # noqa: BLE001
                rejected.append((m.name, f"unavailable ({type(error).__name__}: {str(error)[:200]})"))
        if self.choose == "bench":
            measured = self._resolve_by_bench(prof, rejected)
            if measured is not None:
                return measured
        for m in self.members():
            if m.requested is not None:
                continue
            why = m.supports(prof)
            if why:
                rejected.append((m.name, why))
                continue
            try:
                impl = m.load()
            except Exception as error:  # noqa: BLE001 - a member that cannot be built must not take the operator down
                rejected.append((m.name, f"unavailable ({type(error).__name__}: {str(error)[:200]})"))
                continue
            reason = f"{m.note or m.name + ' member'} for compute capability {prof.cc[0]}.{prof.cc[1]}"
            if rejected:
                reason += "; skipped " + ", ".join(f"{n} [{w}]" for n, w in rejected)
            return Resolved(m.name, impl, reason, tuple(rejected))
        return Resolved(None, None, "no member serves this device: " + "; ".join(f"{n} [{w}]" for n, w in rejected), tuple(rejected))

    def _resolve_by_bench(self, prof: DeviceProfile, rejected: list[tuple[str, str]]) -> Resolved | None:
        """Time every supported member that declares ``bench`` on this device and take the fastest; the winner is remembered per
        device by the autotuner (``LIFERNEL_TUNE=off`` disables the measurement: priority order serves).  Returns ``None`` when
        nothing could be measured, so the priority rule decides."""
        from opendde_kernel.arch.tuning import AUTOTUNER, TuningTable, tune_mode

        if tune_mode() == "off":
            return None
        table = TuningTable(self.name, "member", keys=("member",), default={})
        stored = AUTOTUNER.stored(table, prof, "*")
        loaded: dict[str, Any] = {}
        if stored is not None and stored.get("member") in self._members:
            m = self._members[stored["member"]]
            if m.supports(prof) is None:
                try:
                    return Resolved(m.name, m.load(), f"fastest measured member on {prof.name} (remembered)", ())
                except Exception as error:  # noqa: BLE001
                    rejected.append((m.name, f"unavailable ({type(error).__name__}: {str(error)[:200]})"))
        timings: list[tuple[float, Member]] = []
        for m in self.members():
            why = m.supports(prof)
            if why or m.bench is None or m.requested is not None:
                continue
            try:
                impl = loaded[m.name] = m.load()
                ms = min(m.bench(impl, prof.index) for _ in range(2))
            except Exception as error:  # noqa: BLE001
                rejected.append((m.name, f"bench failed ({type(error).__name__}: {str(error)[:160]})"))
                continue
            timings.append((ms, m))
        if not timings:
            return None
        timings.sort(key=lambda t: t[0])
        best_ms, best = timings[0]
        AUTOTUNER.remember(table, prof, "*", {"member": best.name}, best_ms,
                           extra={"timings_ms": {m.name: round(ms, 4) for ms, m in timings}})
        detail = ", ".join(f"{m.name} {ms:.3f} ms" for ms, m in timings)
        return Resolved(best.name, loaded[best.name], f"fastest measured member on {prof.name} ({detail})", tuple(rejected))

    # convenience ---------------------------------------------------------------------------------------------------------
    def member(self, device=None) -> tuple[str | None, Any]:
        r = self.resolve(device)
        return r.name, r.impl

    def impl(self, device=None) -> Any:
        return self.resolve(device).impl

    def available(self, device=None) -> bool:
        return self.resolve(device).impl is not None

    def warm(self, device=None) -> None:
        r = self.resolve(device)
        if r.name is None:
            return
        m = self._members[r.name]
        if m.warm is not None:
            m.warm(r.impl, device)

    def report(self, device=None) -> dict[str, Any]:
        prof = profile(device)
        out: dict[str, Any] = {"family": self.name, "member": None, "reason": "no CUDA device", "device": None,
                               "compute_capability": None, "numerics": None, "tiles": None, "rejected": [], "members": self.member_names()}
        if prof is None:
            return out
        out["device"] = prof.name
        out["compute_capability"] = f"{prof.cc[0]}.{prof.cc[1]}"
        try:
            r = self.resolve(device)
        except Exception as error:  # noqa: BLE001 - a report never fails
            out["reason"] = f"{type(error).__name__}: {error}"
            return out
        out["member"], out["reason"], out["rejected"] = r.name, r.reason, list(r.rejected)
        if r.name is not None:
            m = self._members[r.name]
            out["numerics"] = m.numerics
            if m.describe is not None:
                try:
                    out["tiles"] = m.describe(r.impl, prof)
                except Exception as error:  # noqa: BLE001
                    out["tiles"] = f"unavailable ({type(error).__name__}: {str(error)[:120]})"
        return out


# ---------------------------------------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------------------------------------
_FAMILIES: dict[str, KernelFamily] = {}


def register_family(family: KernelFamily) -> KernelFamily:
    _FAMILIES[family.name] = family
    return family


def family(name: str) -> KernelFamily:
    try:
        return _FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown kernel family {name!r}; registered: {sorted(_FAMILIES)}") from None


def families() -> list[KernelFamily]:
    return [_FAMILIES[k] for k in sorted(_FAMILIES)]


def reset_all() -> None:
    for f in _FAMILIES.values():
        f.reset()
