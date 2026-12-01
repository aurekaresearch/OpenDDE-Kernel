# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Opt-in C64 BF16 template member with explicit native rounding boundaries.

The gated projections are own Triton code. The contraction keeps the generic
CuEq channel-major operands and einsum; no third-party kernel source is copied.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ModuleNotFoundError as exc:
    if not (exc.name == "triton" or exc.name.startswith("triton.")):
        raise
    triton = tl = libdevice = None

from .template_trimul_strict import (
    _consumer_types, _parameter_signature, strict_decline_reason,
)


if triton is not None:
    @triton.jit
    def _gated64(XG, XP, WG, WP, MASK, OUT, M: tl.constexpr,
                 H: tl.constexpr, HAS_MASK: tl.constexpr,
                 TRANSPOSE: tl.constexpr, BM: tl.constexpr = 64,
                 BN: tl.constexpr = 64):
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        channels = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, 64)
        xg = tl.load(XG + rows[:, None] * 64 + k[None, :], rows[:, None] < M, 0)
        xp = tl.load(XP + rows[:, None] * 64 + k[None, :], rows[:, None] < M, 0)
        wg = tl.load(WG + channels[None, :] * 64 + k[:, None], channels[None, :] < H, 0)
        wp = tl.load(WP + channels[None, :] * 64 + k[:, None], channels[None, :] < H, 0)
        gate_logits = tl.dot(xg, wg).to(tl.bfloat16).to(tl.float32)
        projected = tl.dot(xp, wp).to(tl.bfloat16).to(tl.float32)
        gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate_logits)).to(tl.bfloat16).to(tl.float32)
        if HAS_MASK:
            mask = tl.load(MASK + rows, rows < M, 0).to(tl.float32)
            gate = (mask[:, None] * gate).to(tl.bfloat16).to(tl.float32)
        result = (gate * projected).to(tl.bfloat16)
        valid = (rows[:, None] < M) & (channels[None, :] < H)
        if TRANSPOSE:
            tl.store(OUT + channels[:, None].to(tl.int64) * M + rows[None, :],
                     tl.trans(result), tl.trans(valid))
        else:
            tl.store(OUT + rows[:, None] * H + channels[None, :], result, valid)


def _gated(xg, xp, wg, wp, mask, *, transpose):
    rows = xg.numel() // 64
    width = wg.shape[0]
    output = torch.empty((width, rows) if transpose else (rows, width),
                         device=xg.device, dtype=torch.bfloat16)
    _gated64[(triton.cdiv(rows, 64), triton.cdiv(width, 64))](
        xg, xp, wg, wp, mask if mask is not None else xg, output,
        rows, width, mask is not None, transpose, num_warps=4,
        num_stages=2, enable_fp_fusion=True)
    return output


class SourceTemplateTriMulMember:
    """Cache derived BF16 weights without changing original parameters."""

    def __init__(self, module):
        self.module = module
        self.signature = None
        self.parameters = ()
        self.packed = None
        self.builds = 0
        self.calls = {}

    def _packed_weights(self):
        signature = _parameter_signature(self.module)
        if signature != self.signature:
            m = self.module
            def bf16(t):
                return t.detach().to(torch.bfloat16).contiguous()
            packed = {
                "gi": bf16(torch.cat([m.linear_a_g.weight, m.linear_b_g.weight])),
                "pi": bf16(torch.cat([m.linear_a_p.weight, m.linear_b_p.weight])),
                "go": bf16(m.linear_g.weight), "po": bf16(m.linear_z.weight),
                "niw": bf16(m.layer_norm_in.weight), "nib": bf16(m.layer_norm_in.bias),
                "now": bf16(m.layer_norm_out.weight), "nob": bf16(m.layer_norm_out.bias),
            }
            self.parameters = tuple(m.parameters())
            self.packed, self.signature = packed, signature
            self.builds += 1
        return self.packed

    def __call__(self, z, mask=None):
        reason = strict_decline_reason(self.module, z, mask)
        if reason is not None:
            raise ValueError("source template TriMul declined: " + reason)
        return self._run_eligible(z, mask)

    def _run_eligible(self, z, mask=None):
        return self._run_stages(z, mask, frozenset(("norm_in", "gate_in", "norm_out", "gate_out")))

    def _run_stages(self, z, mask, stages):
        """Diagnostic stage control; the public member uses all four stages."""
        w = self._packed_weights()
        m = self.module
        _, norm_type, _, _ = _consumer_types()
        n = z.shape[0]
        if mask is None:
            mask = z.new_ones((n, n))
        if "norm_in" in stages:
            x = norm_type.forward(m.layer_norm_in, z)
        else:
            from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose
            x = layer_norm_transpose(z[None], w["niw"], w["nib"], eps=1e-5, layout="bijd->bijd")[0]
        if "gate_in" in stages:
            ab = _gated(x, x, w["gi"], w["pi"], mask, transpose=True).reshape(128, 1, n, n)
        else:
            from cuequivariance_ops_torch.gated_gemm_torch import fused_sigmoid_gated_dual_gemm
            ab = fused_sigmoid_gated_dual_gemm(x[None], w["gi"], w["pi"], mask[None], transpose_out=True)
        a, b = torch.chunk(ab, 2, dim=0)
        update = (torch.einsum("dbik,dbjk->dbij", a, b) if m._outgoing
                  else torch.einsum("dbki,dbkj->dbij", a, b))
        del a, b, ab
        if "norm_out" in stages:
            y = norm_type.forward(m.layer_norm_out, update.permute(1, 2, 3, 0)[0])
        else:
            from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose
            y = layer_norm_transpose(update, w["now"], w["nob"], eps=1e-5, layout="dbij->bijd")[0]
        del update
        if "gate_out" in stages:
            result = _gated(x, y, w["go"], w["po"], None, transpose=False).reshape(n, n, 64)
        else:
            from cuequivariance_ops_torch.gated_gemm_torch import fused_sigmoid_gated_dual_gemm_dual_x
            result = fused_sigmoid_gated_dual_gemm_dual_x(x[None], y[None], w["go"], w["po"])[0]
        for stage in ("norm_in", "gate_in", "norm_out", "gate_out"):
            key = ("source_" if stage in stages else "cueq_") + stage
            self.calls[key] = self.calls.get(key, 0) + 1
        return result
