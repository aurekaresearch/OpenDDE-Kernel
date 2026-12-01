"""Bound exact integer one-hot temporaries for the audited OpenDDE consumer.

The row algorithm is selectively backported from our 9ff6e14 implementation;
none of that commit's floating-point aggregation or alias-reuse changes apply.
"""
from __future__ import annotations

import hashlib
import inspect
import weakref


_SOURCE_SHA256 = "441cc82e1dcd2d150d356f758bddc517ce907c0584dfdf6afc68991f1ad25921"
_PATCHED = weakref.WeakSet()


def generate_relative_position_rows(features, *, r_max: int, s_max: int, rows: int = 64):
    import torch
    from torch.nn import functional

    if rows <= 0:
        raise ValueError("rows must be positive")
    asym, residue, entity, token, sym = (features[key] for key in
        ("asym_id", "residue_index", "entity_id", "token_index", "sym_id"))
    n = asym.shape[-1]
    rc, sc = 2 * (r_max + 1), 2 * (s_max + 1)
    with torch.no_grad():
        output = torch.empty((*asym.shape[:-1], n, n, 2 * rc + 1 + sc),
            device=asym.device, dtype=torch.float32)
        for start in range(0, n, rows):
            stop = min(n, start + rows)
            same_chain = (asym[..., start:stop, None] == asym[..., None, :]).long()
            same_residue = (residue[..., start:stop, None] == residue[..., None, :]).long()
            same_entity = (entity[..., start:stop, None] == entity[..., None, :]).long()
            d_residue = torch.clip(residue[..., start:stop, None] - residue[..., None, :] + r_max,
                min=0, max=2 * r_max) * same_chain + (1 - same_chain) * (2 * r_max + 1)
            same_frame = same_chain * same_residue
            d_token = torch.clip(token[..., start:stop, None] - token[..., None, :] + r_max,
                min=0, max=2 * r_max) * same_frame + (1 - same_frame) * (2 * r_max + 1)
            d_chain = torch.clip(sym[..., start:stop, None] - sym[..., None, :] + s_max,
                min=0, max=2 * s_max) * same_entity + (1 - same_entity) * (2 * s_max + 1)
            # All fields contain only integer 0/1, exactly representable in FP32.
            # Field order, final dtype, mutation and return identity match Torch.
            slab = output[..., start:stop, :, :]
            slab[..., :rc].copy_(functional.one_hot(d_residue, rc))
            slab[..., rc:2 * rc].copy_(functional.one_hot(d_token, rc))
            slab[..., 2 * rc].copy_(same_entity)
            slab[..., 2 * rc + 1:].copy_(functional.one_hot(d_chain, sc))
        features["relp"] = output
    return features


def install_relative_position_rows(model, *, threshold_bytes=8 * 2**30, rows=64,
                                   expected_source_sha256=_SOURCE_SHA256):
    """Patch only the verified generator; modified consumer methods stay intact."""
    if threshold_bytes < 0 or rows <= 0:
        raise ValueError("Expected a nonnegative threshold and positive row tile")
    if not callable(getattr(model, "modules", None)):
        return 0
    count = 0
    for module in model.modules():
        if (type(module).__name__ != "RelativePositionEncoding"
                or type(module).__module__ != "opendde.model.modules.embedders"
                or hasattr(module, "_opendde_original_generate_relp")):
            continue
        original = module.generate_relp
        try:
            source = inspect.getsource(original).strip()
        except (OSError, TypeError):
            continue
        if hashlib.sha256(source.encode()).hexdigest() != expected_source_sha256:
            continue
        r_max, s_max = module.r_max, module.s_max

        def generate(features, _original=original, _r=r_max, _s=s_max):
            asym = features["asym_id"]
            width = 4 * (_r + 1) + 1 + 2 * (_s + 1)
            # Guard based on the original INT64 concatenation, not input N alone.
            if asym.numel() * asym.shape[-1] * width * 8 <= threshold_bytes:
                return _original(features)
            return generate_relative_position_rows(features, r_max=_r, s_max=_s, rows=rows)

        module._opendde_original_generate_relp = original
        module._opendde_row_generate_relp = generate
        module.generate_relp = generate
        _PATCHED.add(module)
        count += 1
    return count


def restore_relative_position_rows():
    """Restore only our own active wrapper, preserving subsequent user changes."""
    count = 0
    for module in list(_PATCHED):
        if module.generate_relp is module._opendde_row_generate_relp:
            module.generate_relp = module._opendde_original_generate_relp
            count += 1
        del module._opendde_original_generate_relp
        del module._opendde_row_generate_relp
        _PATCHED.discard(module)
    return count
