"""Build targets for the native MMA attention family; no CUDA import at module import."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionTarget:
    capability: tuple[int, int]
    arch: str
    tag: str
    shared_memory_limit: int
    defines: tuple[str, ...] = ()


def attention_target(capability: tuple[int, int]) -> AttentionTarget:
    cc = tuple(capability)
    if cc == (8, 0):
        return AttentionTarget(cc, "8.0", "sm80", 163 * 1024)
    if cc == (12, 0):
        return AttentionTarget(cc, "12.0", "sm120", 99 * 1024, ("-DTS_SM120",))
    raise ValueError(f"native MMA attention has no qualified build target for cc {cc}")


def current_attention_target(device=None) -> AttentionTarget:
    import torch

    return attention_target(tuple(torch.cuda.get_device_capability(device)))
