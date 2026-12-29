# SPDX-License-Identifier: Apache-2.0
"""One-call deduplication of stock OpenDDE 2.0's four synthetic templates.

The gap one-hot and the evolving trunk pair are *not* zero. Compute the real
first slot, reuse it only inside this call, and retain the consumer's ordered
accumulation. No features, activations or parameters are cached across calls.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import MethodType

_SOURCE = "a9634f8f30e72a87a684c594a92f20b32810149483ec83bfa90377c1278d1f58"
_RECORD = "_opendde_kernel_stock2_dummy_v1"


def _stock(module):
    from opendde.model.modules import pairformer as pf

    if type(module) is not pf.TemplateEmbedder:
        return False
    path = Path(pf.__file__).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SOURCE:
        return False
    for fn, name in (
        (type(module).forward, "forward"),
        (type(module).single_template_forward, "single_template_forward"),
        (pf._get_template_geometry_mask, "_get_template_geometry_mask"),
    ):
        code = getattr(fn, "__code__", None)
        if (
            code is None
            or code.co_name != name
            or fn.__globals__ is not vars(pf)
            or Path(code.co_filename).resolve() != path
        ):
            return False
    return True


def _canonical(torch, features, z):
    if type(features) is not dict or type(z) is not torch.Tensor or z.ndim != 3:
        return False
    n = z.shape[0]
    if not n or z.shape[1] != n or z.device.type not in ("cpu", "cuda"):
        return False
    if z.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    slots = (4, n)
    pairs = (4, n, n)
    fields = (
        ("template_aatype", torch.long, slots),
        ("template_visibility_id", torch.long, slots),
        ("template_token_mask", torch.bool, slots),
        ("template_pseudo_beta_mask", torch.float32, pairs),
        ("template_backbone_frame_mask", torch.float32, pairs),
        ("template_distogram", torch.float32, pairs + (39,)),
        ("template_unit_vector", torch.float32, pairs + (3,)),
    )
    for name, dtype, shape in fields:
        x = features.get(name)
        if (
            type(x) is not torch.Tensor
            or x.dtype != dtype
            or x.device != z.device
            or x.layout != torch.strided
            or x.shape != shape
            or not x.is_contiguous()
            or x.requires_grad
            or x.is_neg()
            or x.is_conj()
        ):
            return False
    # Exactly the stock dummy values, not a test of the geometry mask alone.
    # Bit views reject -0, non-finite data and nonzero values even under FTZ.
    # Keep the reductions on device until the one scalar decision.
    checks = [
        (features["template_aatype"] == 31).all(),
        (features["template_visibility_id"] < 0).all(),
        ~features["template_token_mask"].any(),
    ]
    for name, _, _ in fields[3:]:
        checks.append(torch.count_nonzero(features[name].view(torch.int32)) == 0)
    return bool(torch.stack(checks).all().item())


def _eligible(module, features, z, pair_mask, attention, multiplication):
    import torch

    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or os.environ.get("WORLD_SIZE", "1") != "1"
        or module.n_blocks < 1
        or pair_mask is not None
        or attention != "torch"
        or multiplication != "torch"
        or "single_template_forward" in vars(module)
    ):
        return False
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return False
    if any(
        child.training or child._forward_hooks or child._forward_pre_hooks
        for child in module.modules()
    ):
        return False
    return _canonical(torch, features, z)


def _forward(
    self,
    input_feature_dict,
    z,
    pair_mask=None,
    triangle_attention="torch",
    triangle_multiplicative="torch",
    chunk_size=None,
):
    record = vars(self)[_RECORD]
    counts = record["counts"]
    if type(self).single_template_forward is not record["single"] or not _eligible(
        self,
        input_feature_dict,
        z,
        pair_mask,
        triangle_attention,
        triangle_multiplicative,
    ):
        counts["declined"] += 1
        return record["original"](
            self,
            input_feature_dict,
            z,
            pair_mask,
            triangle_attention,
            triangle_multiplicative,
            chunk_size,
        )
    counts["selected"] += 1
    shape = z.shape
    pair_mask = z.new_ones(z.shape[:-1])
    z = self.layernorm_z(z)
    geometry = record["geometry"](
        input_feature_dict=input_feature_dict, template_id=0, dtype=z.dtype
    )
    value = self.single_template_forward(
        template_id=0,
        input_feature_dict=input_feature_dict,
        z=z,
        pair_mask=pair_mask,
        template_geometry_mask=geometry,
        triangle_attention=triangle_attention,
        triangle_multiplicative=triangle_multiplicative,
        chunk_size=chunk_size,
    )
    counts["single_returned"] += 1
    u = 0
    for _ in range(4):
        u = u + value
    del value, geometry
    result = self.linear_no_bias_u(self.relu(u / (1e-7 + 4)))
    assert result.shape == shape
    counts["completed"] += 1
    return result


def validate(model):
    record = vars(model).get(_RECORD)
    if record is None:
        return
    module = record["binding"].__self__
    if (
        model.template_embedder is not module
        or vars(module).get(_RECORD) is not record
        or vars(module).get("forward") is not record["binding"]
    ):
        raise RuntimeError("P1 dummy template ownership changed")


def install(model):
    """Install explicitly after P1 preparation, without replacing foreign hooks."""
    validate(model)
    if _RECORD in vars(model):
        return False
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("P1 dummy template requires WORLD_SIZE=1")
    module = getattr(model, "template_embedder", None)
    if module is None:
        return False
    if any(
        name in vars(module) for name in ("forward", "single_template_forward", _RECORD)
    ):
        raise RuntimeError("P1 dummy template has a foreign binding")
    if not _stock(module):
        raise ValueError("Unsupported stock2 TemplateEmbedder source")
    from opendde.model.modules import pairformer as pf

    record = dict(
        binding=MethodType(_forward, module),
        original=type(module).forward,
        single=type(module).single_template_forward,
        geometry=pf._get_template_geometry_mask,
        counts=dict(selected=0, single_returned=0, completed=0, declined=0),
    )
    # Put the instance fields in the same dictionaries we just checked. No
    # class/global monkey-patching and no module registration as an nn child.
    vars(module)[_RECORD] = record
    vars(module)["forward"] = record["binding"]
    vars(model)[_RECORD] = record
    return True


def stats(model):
    validate(model)
    return dict(vars(model)[_RECORD]["counts"]) if _RECORD in vars(model) else {}


def uninstall(model):
    validate(model)
    if _RECORD not in vars(model):
        return
    module = model.template_embedder
    del vars(module)["forward"]
    del vars(module)[_RECORD]
    del vars(model)[_RECORD]
