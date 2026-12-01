"""Match OpenFold BF16 LayerNorm affine semantics in template cuEq TriMul.

Explicit, inference-only installer. The default affine member keeps cuEq;
optional members own their arithmetic without changing global aliases or
parameter storage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MethodType
from typing import Any

import torch

_MISSING = object()
_STATE = "_opendde_template_trimul_affine_v1"


def _consumer_api():
    from opendde.model.triangular.layers import OpenFoldLayerNorm
    from opendde.model.triangular.triangular import (
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
        kernel_triangular_mult,
    )

    return (TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming), OpenFoldLayerNorm, kernel_triangular_mult


@dataclass
class TemplateTriMulPrecisionStatus:
    installed: int = 0
    calls: int = 0
    fallbacks: dict[str, int] = field(default_factory=dict)
    _slots: list[Any] = field(default_factory=list, repr=False)
    member: str = "affine"
    strict_calls: int = 0
    strict_fallbacks: dict[str, int] = field(default_factory=dict)
    source_calls: int = 0
    source_fallbacks: dict[str, int] = field(default_factory=dict)
    providers: dict[str, int] = field(default_factory=dict)

    def report(self) -> dict[str, Any]:
        report = {"installed": self.installed, "calls": self.calls, "fallbacks": dict(self.fallbacks)}
        if self.member != "affine":
            report.update(member=self.member, strict_calls=self.strict_calls,
                          strict_fallbacks=dict(self.strict_fallbacks), providers=dict(self.providers))
        if self.member == "source_bf16":
            report.update(source_calls=self.source_calls, source_fallbacks=dict(self.source_fallbacks))
        return report


def _eligible(module, z, selector, norm_type):
    if module.training or torch.is_grad_enabled():
        return "training_or_grad"
    if selector != "cuequivariance":
        return "selector"
    if not isinstance(z, torch.Tensor) or not z.is_cuda or z.dtype != torch.bfloat16:
        return "input"
    if module.c_z != module.c_hidden:
        return "hidden_width"
    for norm in (module.layer_norm_in, module.layer_norm_out):
        if type(norm) is not norm_type or norm.eps != 1e-5:
            return "normalization"
        if any(not isinstance(t, torch.nn.Parameter) or t.dtype not in (torch.float32, torch.bfloat16)
               for t in (norm.weight, norm.bias)):
            return "affine"
    return None


def install_template_trimul_affine_compat(model, *, member: str = "affine") -> TemplateTriMulPrecisionStatus:
    """Install only on known template TriMul classes; explicit opt-in by caller."""
    if member not in ("affine", "strict_bf16", "source_bf16"):
        raise ValueError("template TriMul member must be affine, strict_bf16 or source_bf16")
    previous = model.__dict__.get(_STATE)
    if previous is not None:
        if previous.member != member:
            raise RuntimeError("template TriMul member changed; uninstall before reprepare")
        if all(m.__dict__.get("forward", _MISSING) is owned for m, _, owned in previous._slots):
            return previous
        raise RuntimeError("template TriMul precision installation lost forward ownership")
    classes, norm_type, kernel = _consumer_api()
    status = TemplateTriMulPrecisionStatus(member=member)
    template = getattr(model, "template_embedder", None)
    if template is None:
        return status
    for module in template.modules():
        if type(module) not in classes:
            continue
        prior_slot = module.__dict__.get("forward", _MISSING)
        if prior_slot is not _MISSING:
            # A different instance wrapper may own different arithmetic.
            continue
        prior_forward = module.forward
        strict_member = None
        if member == "strict_bf16":
            from .template_trimul_strict import StrictTemplateTriMulMember
            strict_member = StrictTemplateTriMulMember(module)
        elif member == "source_bf16":
            from .template_trimul_source import SourceTemplateTriMulMember
            strict_member = SourceTemplateTriMulMember(module)

        def forward(self, z, mask=None, triangle_multiplicative="torch", *, _prior=prior_forward, _strict=strict_member):
            reason = _eligible(self, z, triangle_multiplicative, norm_type)
            if reason is not None:
                status.fallbacks[reason] = status.fallbacks.get(reason, 0) + 1
                return _prior(z, mask=mask, triangle_multiplicative=triangle_multiplicative)
            status.calls += 1
            if _strict is not None:
                from .template_trimul_strict import strict_decline_reason
                reason = strict_decline_reason(self, z, mask)
                if reason is None:
                    result = _strict._run_eligible(z, mask)
                    if member == "source_bf16":
                        status.source_calls += 1
                        provider = "own_source_bf16"
                    else:
                        status.strict_calls += 1
                        provider = "own_strict_bf16"
                    status.providers[provider] = status.providers.get(provider, 0) + 1
                    return result
                fallbacks = status.source_fallbacks if member == "source_bf16" else status.strict_fallbacks
                fallbacks[reason] = fallbacks.get(reason, 0) + 1
            if member != "affine":
                status.providers["cuequivariance_affine"] = status.providers.get("cuequivariance_affine", 0) + 1
            return kernel(
                z[None],
                direction="outgoing" if self._outgoing else "incoming",
                mask=z.new_ones(z.shape[:-1])[None] if mask is None else mask,
                norm_in_weight=self.layer_norm_in.weight.to(dtype=z.dtype),
                norm_in_bias=self.layer_norm_in.bias.to(dtype=z.dtype),
                p_in_weight=torch.cat([self.linear_a_p.weight, self.linear_b_p.weight], 0),
                g_in_weight=torch.cat([self.linear_a_g.weight, self.linear_b_g.weight], 0),
                norm_out_weight=self.layer_norm_out.weight.to(dtype=z.dtype),
                norm_out_bias=self.layer_norm_out.bias.to(dtype=z.dtype),
                p_out_weight=self.linear_z.weight,
                g_out_weight=self.linear_g.weight,
                eps=1e-5,
            )[0]

        owned = MethodType(forward, module)
        module.forward = owned
        status._slots.append((module, prior_slot, owned))
    status.installed = len(status._slots)
    setattr(model, _STATE, status)
    return status


def uninstall_template_trimul_affine_compat(model) -> bool:
    """Restore atomically; never overwrite a later owner's forward wrapper."""
    status = model.__dict__.get(_STATE)
    if status is None:
        return True
    if any(m.__dict__.get("forward", _MISSING) is not owned for m, _, owned in status._slots):
        return False
    for module, prior, _ in reversed(status._slots):
        if prior is _MISSING:
            module.__dict__.pop("forward", None)
        else:
            module.forward = prior
    model.__dict__.pop(_STATE)
    return True
