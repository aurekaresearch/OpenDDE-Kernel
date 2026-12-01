"""Device profile: the one description of a CUDA device that every architecture-aware kernel family reads.

A family never asks PyTorch for the compute capability itself; it asks :func:`profile` and decides on the fields below.  Decisions
that depend on memory (shared memory per block, registers) derive from the measured device properties, never from an
architecture name, so a part that was never seen before (a new Blackwell SKU, a cut-down data-center card) is handled by the same
rules as the parts that were.  Importing this module does not load PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# compute capability -> (architecture family, tensor-core instruction path Triton lowers tl.dot to)
_ARCHES = {
    (7, 0): ("volta", "mma.sync"),
    (7, 5): ("turing", "mma.sync"),
    (8, 0): ("ampere-datacenter", "mma.sync"),     # A100 / A800
    (8, 6): ("ampere-workstation", "mma.sync"),    # A10 / A40 / RTX 30
    (8, 7): ("ampere-embedded", "mma.sync"),       # Jetson Orin
    (8, 9): ("ada", "mma.sync"),                   # L40 / RTX 40 / RTX 6000 Ada
    (9, 0): ("hopper", "wgmma"),                   # H100 / H200 / H20
    (10, 0): ("blackwell-datacenter", "tcgen05"),  # B200 / GB200
    (10, 3): ("blackwell-datacenter", "tcgen05"),  # B300 / GB300
    (12, 0): ("blackwell-workstation", "mma.sync"),  # RTX PRO 5000 / 5500 / 6000 Blackwell
    (12, 1): ("blackwell-workstation", "mma.sync"),  # DGX Spark (GB10)
}
# (compute capability) -> ((lower-case device-name token, variant key), ...): parts whose tuned configurations may differ from the
# architecture's reference part.  Only the H20 class today (H20, H20-3e, H20Z: 78 SMs, bf16 dense ~148 TFLOPS vs the H200's 989).
_VARIANTS = {
    (9, 0): (("h20", "h20"),),
}
# conservative per-block opt-in shared memory when the runtime cannot report it (bytes)
_SMEM_FALLBACK = {7: 64 * 1024, 8: 99 * 1024, 9: 227 * 1024, 10: 227 * 1024, 12: 99 * 1024}


@dataclass(frozen=True)
class DeviceProfile:
    """What a kernel family may decide on.  ``cc`` is the compute capability; the memory fields are bytes."""

    index: int
    name: str
    cc: tuple[int, int]
    sm_count: int
    smem_per_block: int            # opt-in dynamic shared memory per block
    smem_per_sm: int               # shared memory per multiprocessor (bounds CTAs per SM)
    regs_per_sm: int
    l2_bytes: int
    total_memory: int
    warp_size: int = 32
    software: dict[str, Any] = field(default_factory=dict, compare=False)   # torch / triton / gluon availability

    @property
    def arch_key(self) -> str:
        """``sm_90``-style key used by tuning tables and the on-disk tuning cache."""
        return f"sm_{self.cc[0]}{self.cc[1]}"

    @property
    def variant(self) -> str | None:
        """A named cut of this architecture whose balance differs from the part the tables were tuned on, or ``None``.

        Compute capability does not separate the H20 (78 SMs, 1/4 of the H100's tensor throughput per SM, cc 9.0) from the H100/H200
        it shares the ISA with, so an entry tuned on one can lose on the other.  The variant is derived from the device name, which
        is the only property that tells the two apart before measuring; tables address it as ``"<arch_key>:<variant>"``."""
        import re

        name = self.name.lower()
        for token, variant in _VARIANTS.get(self.cc, ()):
            if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![0-9])", name):     # "h20" matches "H20-3e" / "H20Z", never "H200"
                return variant
        return None

    @property
    def tuning_keys(self) -> tuple[str, ...]:
        """Table keys to try in order: the variant-qualified key (``sm_90:h20``) first, then the architecture (``sm_90``)."""
        variant = self.variant
        return (f"{self.arch_key}:{variant}", self.arch_key) if variant else (self.arch_key,)

    @property
    def family(self) -> str:
        return _ARCHES.get(self.cc, _ARCHES.get((self.cc[0], 0), ("unknown", "mma.sync")))[0]

    @property
    def tensor_core(self) -> str:
        return _ARCHES.get(self.cc, _ARCHES.get((self.cc[0], 0), ("unknown", "mma.sync")))[1]

    @property
    def has_bf16_tensor_cores(self) -> bool:
        return self.cc >= (8, 0)

    @property
    def has_gluon(self) -> bool:
        return bool(self.software.get("gluon"))

    @property
    def triton_version(self) -> tuple[int, ...] | None:
        return self.software.get("triton")

    def fits_smem(self, bytes_per_block: int, *, ctas_per_sm: int = 1) -> bool:
        """Whether ``ctas_per_sm`` blocks of ``bytes_per_block`` dynamic shared memory (plus the 1 KB system reserve each) fit."""
        return bytes_per_block <= self.smem_per_block and ctas_per_sm * (bytes_per_block + 1024) <= self.smem_per_sm

    def summary(self) -> str:
        sw = self.software
        tri = ".".join(str(x) for x in sw["triton"]) if sw.get("triton") else "none"
        return (f"{self.name} (cc {self.cc[0]}.{self.cc[1]}, {self.family}, {self.tensor_core}, {self.sm_count} SMs, "
                f"smem/block {self.smem_per_block // 1024} KB, smem/SM {self.smem_per_sm // 1024} KB, L2 {self.l2_bytes >> 20} MB, "
                f"{self.total_memory >> 30} GiB; torch {sw.get('torch', '?')}, triton {tri}, gluon {'yes' if sw.get('gluon') else 'no'})")


_SOFTWARE: dict[str, Any] = {}


def _software() -> dict[str, Any]:
    if _SOFTWARE:
        return _SOFTWARE
    import torch

    sw: dict[str, Any] = {"torch": torch.__version__}
    try:
        import triton

        sw["triton"] = tuple(int(x) for x in triton.__version__.split("+")[0].split(".")[:3])
        try:
            import triton.experimental.gluon  # noqa: F401

            sw["gluon"] = True
        except Exception:  # noqa: BLE001
            sw["gluon"] = False
    except Exception:  # noqa: BLE001
        sw["triton"] = None
        sw["gluon"] = False
    _SOFTWARE.update(sw)
    return _SOFTWARE


def device_index(device=None) -> int | None:
    """The CUDA device index of ``device`` (default: the current device), or ``None`` for CPU / no CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return torch.cuda.current_device() if device.index is None else device.index


def profile(device=None) -> DeviceProfile | None:
    """The :class:`DeviceProfile` of ``device``, or ``None`` when it is not a CUDA device.

    Built from the runtime's device properties on every call (a few attribute reads; families cache their decisions per device,
    not this object), so a changed runtime -- or a test faking one -- is seen immediately."""
    import torch

    index = device_index(device)
    if index is None:
        return None
    cc = tuple(int(x) for x in torch.cuda.get_device_capability(index))
    name = torch.cuda.get_device_name(index)
    try:
        props = torch.cuda.get_device_properties(index)
    except Exception:  # noqa: BLE001 - a faked or partially initialised runtime still gets a usable profile
        props = None
    smem_fallback = _SMEM_FALLBACK.get(cc[0], 99 * 1024)
    per_sm = int(getattr(props, "shared_memory_per_multiprocessor", 0) or 0) or smem_fallback + 1024
    optin = int(getattr(props, "shared_memory_per_block_optin", 0) or 0) or min(smem_fallback, per_sm - 1024)
    prof = DeviceProfile(
        index=index, name=name, cc=cc,
        sm_count=int(getattr(props, "multi_processor_count", 0) or 0),
        smem_per_block=optin, smem_per_sm=per_sm,
        regs_per_sm=int(getattr(props, "regs_per_multiprocessor", 0) or 65536),
        l2_bytes=int(getattr(props, "L2_cache_size", 0) or 0),
        total_memory=int(getattr(props, "total_memory", 0) or 0),
        warp_size=int(getattr(props, "warp_size", 32) or 32),
        software=_software(),
    )
    return prof


def all_profiles() -> list[DeviceProfile]:
    import torch

    if not torch.cuda.is_available():
        return []
    return [p for p in (profile(i) for i in range(torch.cuda.device_count())) if p is not None]


def reset() -> None:
    _SOFTWARE.clear()
