"""Per-architecture tuning tables and the opt-in on-device autotuner.

A :class:`TuningTable` is the family's declarative knowledge: for each architecture key (``sm_90``) and shape class (``"*"``,
``"C384"``, ``"N<=1024"``) one configuration dict (tiles, warps, stages) with its provenance (where and how it was measured).  A
device whose architecture has no entry gets the family's default, and every candidate is checked against the device's shared
memory with the family's own estimate -- a tile that does not fit is replaced by the largest table entry that does, never
launched to fail.

The :class:`Autotuner` closes the gap for hardware nobody measured: ``LIFERNEL_TUNE=sweep`` times the family's candidate
configurations on the first call of a (family, stage, architecture, shape class) and stores the winner under
``$LIFERNEL_TUNE_CACHE`` (default ``~/.cache/opendde_kernel/tuning/<arch>/<device>.json``); ``LIFERNEL_TUNE=cache`` (the default)
uses a stored winner when one exists and the table otherwise; ``LIFERNEL_TUNE=off`` uses the tables only.  Only members that
declare ``tunable`` take part, and a family may pass a ``validate`` callback that rejects a candidate whose result leaves the
member's numerics class, so a sweep can change the time but not the result.  The environment override
``LIFERNEL_<FAMILY>_<STAGE>_TILES`` ("k=v,k=v" or the positional order of :attr:`TuningTable.keys`) wins over everything, for A/B
research.

Importing this module does not load PyTorch.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from opendde_kernel.arch.device import DeviceProfile

Config = dict[str, Any]


def _env_name(family: str, stage: str) -> str:
    stage_part = f"_{stage.upper()}" if stage and stage != "*" else ""
    return f"LIFERNEL_{family.upper().replace('-', '_')}{stage_part}_TILES"


def parse_override(text: str, keys: tuple[str, ...]) -> Config:
    """``"k=v,k=v"`` or positional ``"v,v,v"`` in the order of ``keys``; integers where they parse."""
    items = [x.strip() for x in text.split(",") if x.strip()]
    out: Config = {}
    if all("=" in x for x in items):
        for x in items:
            k, v = x.split("=", 1)
            out[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else v.strip()
        return out
    if len(items) != len(keys):
        raise ValueError(f"tile override {text!r}: expected {len(keys)} values in the order {keys} or k=v pairs")
    return {k: (int(v) if v.lstrip("-").isdigit() else v) for k, v in zip(keys, items)}


@dataclass
class TuningTable:
    family: str
    stage: str = "*"
    keys: tuple[str, ...] = ()
    default: Config = field(default_factory=dict)
    table: dict[str, dict[str, Config]] = field(default_factory=dict)       # arch_key -> shape_class -> config
    provenance: dict[str, str] = field(default_factory=dict)                # arch_key -> how the entry was measured
    smem_bytes: Callable[[Config, str], int] | None = None                  # (config, shape class) -> bytes, for the fit check
    ctas_per_sm: int = 1
    fallback: Config | None = None                                          # the config that fits every supported part
    env_name: str | None = None                                             # override of the derived LIFERNEL_<FAMILY>_<STAGE>_TILES

    @property
    def env(self) -> str:
        return self.env_name or _env_name(self.family, self.stage)

    def entry(self, arch_key: str, shape_class: str = "*") -> Config | None:
        """The entry for one key (``sm_90`` or a variant-qualified ``sm_90:h20``); a variant key falls back to nothing here --
        :meth:`entry_for` walks a profile's keys in order."""
        sub = self.table.get(arch_key)
        if not sub and ":" not in arch_key:
            # a point release (sm_103) inherits its major's entry (sm_100) when it has none of its own
            major = arch_key[:-1] + "0"
            sub = self.table.get(major)
        if not sub:
            return None
        return sub.get(shape_class, sub.get("*"))

    def entry_for(self, prof: DeviceProfile, shape_class: str = "*") -> tuple[Config | None, str | None]:
        """``(config, key)`` for ``prof``: the first of ``prof.tuning_keys`` (variant first, e.g. ``sm_90:h20``, then ``sm_90``)
        that has an entry for ``shape_class`` (or ``"*"``)."""
        for key in prof.tuning_keys:
            cfg = self.entry(key, shape_class)
            if cfg is not None:
                return cfg, key
        return None, None

    def fits(self, cfg: Config, prof: DeviceProfile, shape_class: str = "*") -> bool:
        if self.smem_bytes is None:
            return True
        try:
            return prof.fits_smem(int(self.smem_bytes(cfg, shape_class)), ctas_per_sm=self.ctas_per_sm)
        except Exception:  # noqa: BLE001 - an estimate that cannot be formed does not block the launch
            return True

    def lookup(self, prof: DeviceProfile, shape_class: str = "*", *, tuned: Config | None = None) -> tuple[Config, str]:
        """``(config, source)`` for ``prof``: the environment override, else a tuned winner, else the table, else the default;
        a configuration that does not fit the device's shared memory is replaced by the fallback (``source`` says so)."""
        override = os.environ.get(self.env, "").strip()
        if override:
            return dict(parse_override(override, self.keys)), f"override {self.env}"
        if tuned is not None:
            cfg, source = dict(tuned), "autotuned"
        else:
            cfg, key = self.entry_for(prof, shape_class)
            if cfg is not None:
                source = f"table {key}" + (f" [{self.provenance[key]}]" if key in self.provenance else "")
                cfg = dict(cfg)
            else:
                cfg, source = dict(self.default), "default (architecture not in the table)"
        if not self.fits(cfg, prof, shape_class) and self.fallback is not None:
            return dict(self.fallback), source + "; exceeds this part's shared memory -> fallback"
        return cfg, source


# ---------------------------------------------------------------------------------------------------------------------------
# autotuner with a persistent per-device cache
# ---------------------------------------------------------------------------------------------------------------------------
def tune_mode() -> str:
    mode = os.environ.get("LIFERNEL_TUNE", "cache").strip().lower()
    if mode not in {"off", "cache", "sweep"}:
        raise ValueError("LIFERNEL_TUNE must be off, cache or sweep")
    return mode


def cache_dir() -> Path:
    return Path(os.environ.get("LIFERNEL_TUNE_CACHE") or Path.home() / ".cache" / "opendde_kernel" / "tuning").expanduser()


class Autotuner:
    """Resolve the configuration of (table, device, shape class), sweeping candidates when allowed and remembering the winner."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory
        self._loaded: dict[str, dict] = {}
        self.stats = {"sweeps": 0, "cache_hits": 0, "rejected": 0}

    def _file(self, prof: DeviceProfile) -> Path:
        name = "".join(ch if ch.isalnum() else "_" for ch in prof.name).strip("_").lower()
        return (self.directory or cache_dir()) / prof.arch_key / f"{name}.json"

    def _load(self, prof: DeviceProfile) -> dict:
        path = self._file(prof)
        key = str(path)
        if key not in self._loaded:
            try:
                self._loaded[key] = json.loads(path.read_text()) if path.is_file() else {}
            except Exception:  # noqa: BLE001 - a damaged cache is ignored, not fatal
                self._loaded[key] = {}
        return self._loaded[key]

    def _store(self, prof: DeviceProfile, data: dict) -> None:
        path = self._file(prof)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            tmp.replace(path)
        except Exception:  # noqa: BLE001 - an unwritable cache only costs the next process a sweep
            pass
        self._loaded[str(path)] = data

    def stored(self, table: TuningTable, prof: DeviceProfile, shape_class: str) -> Config | None:
        rec = self._load(prof).get(f"{table.family}/{table.stage}", {}).get(shape_class)
        return None if rec is None else dict(rec["config"])

    def resolve(self, table: TuningTable, prof: DeviceProfile, shape_class: str = "*", *,
                candidates: Callable[[], Iterable[Config]] | None = None,
                bench: Callable[[Config], float] | None = None,
                validate: Callable[[Config], bool] | None = None,
                repeats: int = 3) -> tuple[Config, str]:
        """The configuration to launch with.  ``bench(cfg)`` returns milliseconds (or raises for an unlaunchable config);
        ``validate(cfg)`` returns False for a config whose result leaves the numerics class.  A sweep runs only in
        ``LIFERNEL_TUNE=sweep`` and only when the family supplied ``candidates`` and ``bench``."""
        mode = tune_mode()
        if mode == "off" or os.environ.get(table.env, "").strip():
            return table.lookup(prof, shape_class)
        tuned = self.stored(table, prof, shape_class)
        if tuned is not None:
            self.stats["cache_hits"] += 1
            return table.lookup(prof, shape_class, tuned=tuned)
        if mode != "sweep" or candidates is None or bench is None:
            return table.lookup(prof, shape_class)
        base, base_source = table.lookup(prof, shape_class)
        results: list[tuple[float, Config]] = []
        for cfg in candidates():
            cfg = dict(cfg)
            if not table.fits(cfg, prof, shape_class):
                continue
            try:
                ms = min(bench(cfg) for _ in range(repeats))
            except Exception:  # noqa: BLE001 - a candidate that fails to compile or launch is simply not a candidate
                continue
            if validate is not None and not validate(cfg):
                self.stats["rejected"] += 1
                continue
            results.append((ms, cfg))
        self.stats["sweeps"] += 1
        if not results:
            return base, base_source
        try:
            base_ms = min(bench(base) for _ in range(repeats))
        except Exception:  # noqa: BLE001
            base_ms = float("inf")
        best_ms, best = min(results, key=lambda r: r[0])
        if best_ms >= base_ms * 0.98:          # the table already wins: remember that too, so the sweep is not repeated
            best_ms, best = base_ms, dict(base)
        data = self._load(prof)
        data.setdefault(f"{table.family}/{table.stage}", {})[shape_class] = {
            "config": best, "ms": round(best_ms, 4), "table_ms": None if base_ms == float("inf") else round(base_ms, 4),
            "candidates": len(results), "device": prof.name, "cc": f"{prof.cc[0]}.{prof.cc[1]}",
            "torch": prof.software.get("torch"), "triton": ".".join(map(str, prof.software["triton"])) if prof.software.get("triton") else None,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._store(prof, data)
        return dict(best), f"autotuned ({len(results)} candidates, {best_ms:.3f} ms vs table {base_ms:.3f} ms)"

    def remember(self, table: TuningTable, prof: DeviceProfile, shape_class: str, config: Config, ms: float, *, extra: dict | None = None) -> None:
        """Store a decision made outside :meth:`resolve` (e.g. a family's member benchmark) in the same per-device file."""
        data = self._load(prof)
        rec = {"config": dict(config), "ms": round(ms, 4), "device": prof.name, "cc": f"{prof.cc[0]}.{prof.cc[1]}",
               "torch": prof.software.get("torch"), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
        if extra:
            rec.update(extra)
        data.setdefault(f"{table.family}/{table.stage}", {})[shape_class] = rec
        self._store(prof, data)

    def forget(self, prof: DeviceProfile, family: str | None = None) -> None:
        data = self._load(prof)
        if family is None:
            data.clear()
        else:
            for k in [k for k in data if k.split("/")[0] == family]:
                del data[k]
        self._store(prof, data)


AUTOTUNER = Autotuner()
