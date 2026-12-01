"""CPU contracts of the diffusion fusion (opendde_kernel.integrations.opendde_diffusion_fusion) on OpenDDE-shaped fakes.

The fakes reproduce OpenDDE's module layout and forward math (AttentionPairBias / Attention / AdaptiveLayerNorm /
ConditionedTransitionBlock / DiffusionTransformer, the conditioning hand-off and DiffusionModule.normalize) so the fused
forward can be checked against the original formulation without OpenDDE installed.  fp32 on CPU: the two must agree to
GEMM-ordering noise.
"""

from __future__ import annotations

import math
import gc
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from opendde_kernel.integrations import opendde_diffusion_fusion as fusion
from opendde_kernel.ops import local_pair_bias_attention as lpa

torch.manual_seed(0)
C_A, C_S, C_Z, H, NS, N = 32, 24, 16, 4, 2, 40
C_ATOMPAIR, NQ, NK, N_ATOM = 8, 8, 32, 61


def test_graph_key_device_identity_and_static_contiguous_copy_contract():
    cpu = torch.empty(2, 3)
    meta = torch.empty(2, 3, device="meta")
    assert fusion._graph_key(cpu) != fusion._graph_key(meta)
    strided = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::2]
    assert not strided.is_contiguous()
    assert fusion._graph_key(strided) == fusion._graph_key(strided.contiguous())
    # Exercise actual __call__ using CPU buffers and a replay stand-in. No
    # CUDA capture occurs; copy_ must preserve logical values, not source stride.
    runner = object.__new__(fusion._GraphRunner)
    runner.static_in = (torch.zeros(2, 3),)
    runner.static_out = torch.empty(2, 3)

    class Replay:
        def replay(self):
            runner.static_out.copy_(runner.static_in[0] + 1)

    runner.graph = Replay()
    first = runner(strided)
    second = runner(strided + 10)
    torch.testing.assert_close(first, strided + 1, rtol=0, atol=0)
    torch.testing.assert_close(second, strided + 11, rtol=0, atol=0)
    assert first.data_ptr() != runner.static_out.data_ptr()


def permute_final_dims(t, inds):
    zero_index = -1 * len(inds)
    first_inds = list(range(len(t.shape[: zero_index])))
    return t.permute(first_inds + [zero_index + i for i in inds])


class LayerNorm(nn.Module):
    def __init__(self, c, create_scale=True, create_offset=True, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(c)) if create_scale else None
        self.bias = nn.Parameter(torch.zeros(c)) if create_offset else None
        self.c = c

    def forward(self, x):
        return F.layer_norm(x, (self.c,), self.weight, self.bias, self.eps)


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, c_a, c_s):
        super().__init__()
        self.layernorm_a = LayerNorm(c_a, create_scale=False, create_offset=False)
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_s = nn.Linear(c_s, c_a)
        self.linear_nobias_s = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a, s):
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        return torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)


class Attention(nn.Module):
    def __init__(self, c, c_hidden, num_heads):
        super().__init__()
        self.num_heads, self.c_hidden = num_heads, c_hidden
        self.linear_q = nn.Linear(c, c_hidden * num_heads)
        self.linear_k = nn.Linear(c, c_hidden * num_heads, bias=False)
        self.linear_v = nn.Linear(c, c_hidden * num_heads, bias=False)
        self.linear_o = nn.Linear(c_hidden * num_heads, c, bias=False)
        self.linear_g = nn.Linear(c, c_hidden * num_heads, bias=False)

    def _prep_qkv(self, q_x, kv_x, apply_scale=True):
        q, k, v = self.linear_q(q_x), self.linear_k(kv_x), self.linear_v(kv_x)
        q, k, v = (t.view(t.shape[:-1] + (self.num_heads, -1)).transpose(-2, -3) for t in (q, k, v))
        if apply_scale:
            q = q / math.sqrt(self.c_hidden)
        return q, k, v

    def _wrap_up(self, o, q_x):
        g = torch.sigmoid(self.linear_g(q_x)).view(o.shape)
        return self.linear_o((o * g).flatten(-2))

    def forward(self, q_x, kv_x, attn_bias=None, trunked_attn_bias=None, n_queries=None, n_keys=None):
        q, k, v = self._prep_qkv(q_x, kv_x)
        if n_queries and n_keys:
            # OpenDDE's _local_attention: windows of n_keys centred on blocks of n_queries, zero-padded keys with -inf bias
            o = _local_attention_reference(q, k, v, trunked_attn_bias, n_queries, n_keys)
        else:
            if attn_bias.dim() != q.dim():
                attn_bias = attn_bias.unsqueeze(-3)
            o = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=attn_bias.float(), scale=1.0)
        return self._wrap_up(o.transpose(-2, -3), q_x)


def _local_attention_reference(q, k, v, bias, n_queries, n_keys):
    """q, k, v: [NS, H, N, D]; bias: [NS|1, H, NB, NQ, NK] -> [NS, H, N, D]: OpenDDE's padded/unfolded formulation
    (keys zero-padded by (n_keys - n_queries) / 2 on the left, padded keys and queries get a -1e10 bias)."""
    ns, h, n, d = q.shape
    nb = math.ceil(n / n_queries)
    pad_left = (n_keys - n_queries) // 2
    pad_right = int((nb - 1 / 2) * n_queries + n_keys / 2 - n + 1 / 2)
    qp = F.pad(q, (0, 0, 0, nb * n_queries - n)).reshape(ns, h, nb, n_queries, d)
    kp = F.pad(k, (0, 0, pad_left, pad_right)).unfold(2, n_keys, n_queries).movedim(-1, -2)   # [NS, H, NB, NK, D]
    vp = F.pad(v, (0, 0, pad_left, pad_right)).unfold(2, n_keys, n_queries).movedim(-1, -2)
    cols = torch.arange(nb)[:, None] * n_queries - pad_left + torch.arange(n_keys)[None, :]     # original key index per window
    rows = torch.arange(nb)[:, None] * n_queries + torch.arange(n_queries)[None, :]
    pad_bias = torch.zeros(nb, n_queries, n_keys)
    pad_bias[((cols < 0) | (cols >= n))[:, None, :].expand(nb, n_queries, n_keys)] = -1e10
    pad_bias[(rows >= n)[:, :, None].expand(nb, n_queries, n_keys)] = -1e10
    s = torch.einsum("nhbid,nhbjd->nhbij", qp, kp) + pad_bias + bias
    o = torch.einsum("nhbij,nhbjd->nhbid", torch.softmax(s, -1), vp).reshape(ns, h, nb * n_queries, d)
    return o[:, :, :n]


class AttentionPairBias(nn.Module):
    def __init__(self, c_a, c_s, c_z, n_heads, cross=False):
        super().__init__()
        self.has_s, self.n_heads, self.cross_attention_mode = True, n_heads, cross
        self.layernorm_a = AdaptiveLayerNorm(c_a, c_s)
        if cross:
            self.layernorm_kv = AdaptiveLayerNorm(c_a, c_s)
        self.attention = Attention(c_a, c_a // n_heads, n_heads)
        self.layernorm_z = LayerNorm(c_z, create_offset=False)
        self.linear_nobias_z = nn.Linear(c_z, n_heads, bias=False)
        self.linear_a_last = nn.Linear(c_s, c_a)

    @staticmethod
    def _align_bias_to_query(bias, q, n_pair_dims):
        target_ndim = len(q.shape[:-2]) + 1 + n_pair_dims
        while bias.dim() < target_ndim:
            bias = bias.unsqueeze(dim=bias.dim() - (1 + n_pair_dims))
        return bias

    def forward(self, a, s, z, n_queries=None, n_keys=None, enable_efficient_fusion=False, extra_attn_bias=None, **_):
        a = self.layernorm_a(a, s)
        kv = self.layernorm_kv(a, s) if self.cross_attention_mode else a
        if n_queries and n_keys:
            bias = permute_final_dims(self.linear_nobias_z(self.layernorm_z(z)), [3, 0, 1, 2])
            bias = self._align_bias_to_query(bias, a, n_pair_dims=3)
            a = self.attention(a, kv, trunked_attn_bias=bias, n_queries=n_queries, n_keys=n_keys)
        else:
            if enable_efficient_fusion:
                weight = (self.linear_nobias_z.weight * self.layernorm_z.weight[None, :])[:, :, None, None]
                bias = F.conv2d(z, weight)
            else:
                bias = permute_final_dims(self.linear_nobias_z(self.layernorm_z(z)), [2, 0, 1])
            if extra_attn_bias is not None:
                extra = extra_attn_bias
                while len(extra.shape) < len(bias.shape) - 1:
                    extra = extra.unsqueeze(0)
                if len(extra.shape) == len(bias.shape) - 1:
                    extra = extra.unsqueeze(-3)
                bias = bias + extra.to(bias.dtype)
            bias = self._align_bias_to_query(bias, a, n_pair_dims=2)
            a = self.attention(a, kv, attn_bias=bias)
        return torch.sigmoid(self.linear_a_last(s)) * a


class ConditionedTransitionBlock(nn.Module):
    def __init__(self, c_a, c_s, n=2):
        super().__init__()
        self.adaln = AdaptiveLayerNorm(c_a, c_s)
        self.linear_nobias_a1 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_a2 = nn.Linear(c_a, n * c_a, bias=False)
        self.linear_nobias_b = nn.Linear(n * c_a, c_a, bias=False)
        self.linear_s = nn.Linear(c_s, c_a)

    def forward(self, a, s):
        a = self.adaln(a, s)
        b = F.silu(self.linear_nobias_a1(a)) * self.linear_nobias_a2(a)
        return torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)


class DiffusionTransformerBlock(nn.Module):
    def __init__(self, c_a, c_s, c_z, n_heads, cross=False):
        super().__init__()
        self.attention_pair_bias = AttentionPairBias(c_a, c_s, c_z, n_heads, cross)
        self.conditioned_transition_block = ConditionedTransitionBlock(c_a, c_s)
        self.residual_path = nn.Identity()

    def forward(self, a, s, z, **kw):
        a = self.attention_pair_bias(a, s, z, **kw) + a
        return self.conditioned_transition_block(a, s) + a, s, z


class DiffusionTransformer(nn.Module):
    def __init__(self, c_a, c_s, c_z, n_blocks, n_heads, cross=False):
        super().__init__()
        self.blocks = nn.ModuleList(DiffusionTransformerBlock(c_a, c_s, c_z, n_heads, cross) for _ in range(n_blocks))
        self.blocks_per_ckpt = None

    def forward(self, a, s, z, n_queries=None, n_keys=None, chunk_size=None, enable_efficient_fusion=False, extra_attn_bias=None):
        for block in self.blocks:
            a, s, z = block(a, s, z, n_queries=n_queries, n_keys=n_keys, enable_efficient_fusion=enable_efficient_fusion,
                            extra_attn_bias=extra_attn_bias)
        return a


class DiffusionConditioning(nn.Module):
    def forward(self, t, s, z_pair):
        return s + t, z_pair


class DiffusionModule(nn.Module):
    def __init__(self, cross=False):
        super().__init__()
        self.diffusion_conditioning = DiffusionConditioning()
        self.normalize = LayerNorm(C_Z, create_scale=False, create_offset=False)
        self.diffusion_transformer = DiffusionTransformer(C_A, C_S, C_Z, 3, H)
        self.atom_transformer = DiffusionTransformer(C_A, C_S, C_ATOMPAIR, 2, H, cross=True)

    def f_forward(self, t, a, s, z_pair, efficient, extra=None):
        """OpenDDE's f_forward tail: conditioning -> normalise/permute (efficient) -> token transformer."""
        s_single, z_pair = self.diffusion_conditioning(t, s, z_pair)
        if efficient:
            z = self.normalize(z_pair.to(torch.float32))
            z = permute_final_dims(z, [2, 0, 1]).contiguous()
        else:
            z = z_pair.to(torch.float32)
        return self.diffusion_transformer(a=a, s=s_single, z=z, enable_efficient_fusion=efficient, extra_attn_bias=extra)


def _randomize(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 0.3)
            elif "layernorm" in name:
                p.uniform_(0.7, 1.3)
            else:
                p.normal_(0, 0.3)
    return model.eval()


@pytest.fixture
def model():
    return _randomize(DiffusionModule())


@pytest.mark.parametrize("force_module_path", [True, False])
def test_cross_attention_uses_sequential_adaln_in_module_and_fast_paths(monkeypatch, force_module_path):
    transformer = _randomize(DiffusionTransformer(C_A, C_S, C_Z, 3, H, cross=True))
    a, s, z = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(N, N, C_Z)
    with torch.no_grad():
        expected = transformer(a, s, z)
    calls = []
    original = fusion._run_block_inference_modules

    def observe(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(fusion, "_run_block_inference_modules", observe)
    if force_module_path:
        monkeypatch.setattr(fusion, "_token_block_fusable", lambda block: False)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(transformer)
    try:
        with torch.no_grad():
            actual = transformer(a, s, z)
    finally:
        fusion.uninstall_opendde_diffusion_pair_bias_fusion(transformer)
    assert status.installed == 1 and status.calls == 1
    assert len(calls) == (3 if force_module_path else 0), "must exercise the requested real path"
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_cross_attention_generic_path_matches_source_and_gradients(monkeypatch):
    """Grad-enabled generic route must retain the same sequential KV AdaLN."""
    transformer = _randomize(DiffusionTransformer(C_A, C_S, C_Z, 1, H, cross=True))
    a = torch.randn(NS, 7, C_A, requires_grad=True)
    s = torch.randn(NS, 7, C_S, requires_grad=True)
    z = torch.randn(7, 7, C_Z, requires_grad=True)
    inputs_before = [v.detach().clone() for v in (a, s, z)]
    grad_inputs = (a, s, z) + tuple(transformer.parameters())
    with torch.autocast("cpu", enabled=False):
        expected = transformer(a, s, z)
        expected_grads = torch.autograd.grad(expected.square().mean(), grad_inputs)
    calls = []
    original = fusion._run_block

    def observe(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(fusion, "_run_block", observe)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(transformer)
    try:
        with torch.autocast("cpu", enabled=False):
            actual = transformer(a, s, z)
            actual_grads = torch.autograd.grad(actual.square().mean(), grad_inputs)
    finally:
        fusion.uninstall_opendde_diffusion_pair_bias_fusion(transformer)
    assert status.calls == 1 and len(calls) == 1
    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-4)
    for actual_input, original_input in zip((a, s, z), inputs_before):
        torch.testing.assert_close(actual_input, original_input, rtol=0, atol=0)


@pytest.mark.parametrize("efficient", [True, False])
@pytest.mark.parametrize("with_extra", [True, False])
def test_fused_token_transformer_matches_original(model, efficient, with_extra):
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z_pair = torch.randn(N, N, C_Z)
    extra = torch.zeros(N, N)
    extra[:, -5:] = -1e9
    extra = extra if with_extra else None
    with torch.no_grad():
        ref = model.f_forward(t, a, s, z_pair, efficient, extra)
        status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
        out1 = model.f_forward(t, a, s, z_pair, efficient, extra)
        out2 = model.f_forward(t, a, s, z_pair, efficient, extra)
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)
    torch.testing.assert_close(out1, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2, ref, rtol=1e-4, atol=1e-4)
    assert status.installed == 2 and status.conditioning_hooks == 1 and status.normalize_hooks == 1
    assert status.merged_weights == 5 and status.calls == 2 and status.fallbacks == 0
    assert status.bias_builds == 1 and status.bias_cache_hits == 1          # the second step reused the projection
    assert status.bias_cache_bytes == 3 * H * N * N * 4
    # uninstalled: the original forward is back
    with torch.no_grad():
        torch.testing.assert_close(model.f_forward(t, a, s, z_pair, efficient, extra), ref)


def test_pair_bias_cache_follows_the_pair_tensor(model):
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z1, z2 = torch.randn(N, N, C_Z), torch.randn(N, N, C_Z)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
    with torch.no_grad():
        model.f_forward(t, a, s, z1, True)
        model.f_forward(t, a, s, z1, True)
        assert (status.bias_builds, status.bias_cache_hits) == (1, 1)
        model.f_forward(t, a, s, z2, True)                        # a different pair tensor: rebuild
        assert (status.bias_builds, status.bias_cache_hits) == (2, 1)
        z2.mul_(1.0)                                              # in-place edit bumps the version: rebuild
        model.f_forward(t, a, s, z2, True)
        assert (status.bias_builds, status.bias_cache_hits) == (3, 1)
        model.f_forward(t, a, s, z2, False)                       # another formulation of the same tensor: its own entry
        assert status.bias_builds == 4
        out_cached = model.f_forward(t, a, s, z2, True)
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)
    with torch.no_grad():
        torch.testing.assert_close(out_cached, model.f_forward(t, a, s, z2, True), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("change", ["storage", "dtype", "shape", "stride"])
def test_pair_epoch_detects_same_tensor_data_rebinding_without_version_change(change):
    pair = torch.arange(32, dtype=torch.float32).reshape(2, 2, 8).clone()
    epoch = fusion._PairEpoch()
    epoch.observe(pair)
    previous_epoch = epoch.epoch
    old_key = (id(pair), pair._version)  # frozen legacy key, no Git required
    if change == "storage":
        pair.data = torch.ones_like(pair)
    elif change == "dtype":
        pair.data = pair.to(torch.bfloat16)
    elif change == "shape":
        pair.data = pair.reshape(1, 4, 8)
    else:
        pair.data = pair.transpose(0, 1)
    assert (id(pair), pair._version) == old_key
    epoch.observe(pair)
    assert epoch.epoch > previous_epoch


def test_merged_weights_parameter_alias_replacement_rebuilds_cpu_cache():
    block = _randomize(DiffusionTransformerBlock(C_A, C_S, C_Z, H))
    old_weight = block.attention_pair_bias.attention.linear_q.weight
    legacy = (old_weight.data_ptr(), old_weight._version)
    cached = fusion._token_block_weights(block, torch.float32)
    replacement = nn.Parameter(old_weight.detach().t())
    assert (replacement.data_ptr(), replacement._version) == legacy
    assert not torch.equal(replacement, old_weight)
    block.attention_pair_bias.attention.linear_q.weight = replacement
    rebuilt = fusion._token_block_weights(block, torch.float32)
    assert rebuilt is not cached
    torch.testing.assert_close(rebuilt.w_qkvg[:C_A], replacement, rtol=0, atol=0)


def test_packed_weight_owner_keeps_replaced_parameter_alive_until_rebuild():
    block = _randomize(DiffusionTransformerBlock(C_A, C_S, C_Z, H))
    old = block.attention_pair_bias.attention.linear_q.weight
    watch = weakref.ref(old)
    with torch.no_grad():
        fusion._token_block_weights(block, torch.float32)
    block.attention_pair_bias.attention.linear_q.weight = nn.Parameter(old.detach().clone())
    del old
    gc.collect()
    assert watch() is not None
    with torch.no_grad():
        fusion._token_block_weights(block, torch.float32)
    gc.collect()
    assert watch() is None


def test_detached_packed_buffers_without_source_refs_do_not_retain_parameter_negative_control():
    block = _randomize(DiffusionTransformerBlock(C_A, C_S, C_Z, H))
    old = block.attention_pair_bias.attention.linear_q.weight
    watch = weakref.ref(old)
    with torch.no_grad():
        owner = fusion._token_block_weights(block, torch.float32)
    # Reproduce the pre-fix owner contract without relying on historical Git.
    del owner.source_parameters
    block.attention_pair_bias.attention.linear_q.weight = nn.Parameter(old.detach().clone())
    del old
    gc.collect()
    assert watch() is None and owner.w_qkvg is not None


def test_normalization_and_bias_source_refs_release_with_request_caches(monkeypatch):
    model = DiffusionModule()
    model.diffusion_transformer = DiffusionTransformer(C_A, C_S, C_Z, 1, H)
    model.normalize = LayerNorm(C_Z, create_scale=True, create_offset=True)
    # No packed-weight owner is created: this directly checks the independent
    # all-layer-bias and normalize cache ownership, including non-fusable use.
    monkeypatch.setattr(fusion, "_run_block_inference", lambda block, a, s, bias: a)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
    old_norm = model.normalize.weight
    old_bias = model.diffusion_transformer.blocks[0].attention_pair_bias.linear_nobias_z.weight
    norm_watch, bias_watch = weakref.ref(old_norm), weakref.ref(old_bias)
    a, s, t = torch.randn(1, 4, C_A), torch.randn(1, 4, C_S), torch.randn(1, 1, C_S)
    pair = torch.randn(4, 4, C_Z)
    try:
        with torch.no_grad():
            for _ in range(200):
                model.f_forward(t, a, s, pair, True)
        assert (status.bias_builds, status.bias_cache_hits) == (1, 199)
        model.normalize.weight = nn.Parameter(old_norm.detach().clone())
        model.diffusion_transformer.blocks[0].attention_pair_bias.linear_nobias_z.weight = nn.Parameter(old_bias.detach().clone())
        del old_norm, old_bias
        gc.collect()
        assert norm_watch() is not None and bias_watch() is not None
        model._lifernel_diffusion_release_caches_v1()
        gc.collect()
        assert norm_watch() is None and bias_watch() is None
    finally:
        fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)


def test_fixed_200_step_bias_reuse_and_normalize_affine_invalidation(monkeypatch):
    model = DiffusionModule()
    model.diffusion_transformer = DiffusionTransformer(C_A, C_S, C_Z, 1, H)
    model.normalize = LayerNorm(C_Z, create_scale=True, create_offset=True)
    model = _randomize(model)
    a, s, t = torch.randn(1, 4, C_A), torch.randn(1, 4, C_S), torch.randn(1, 1, C_S)
    pair = torch.randn(4, 4, C_Z)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
    try:
        with torch.no_grad():
            # Bound CPU test cost: execute the real cache/epoch/normalization
            # path 200 times, with a cheap transformer body. Numerical block
            # equivalence is checked below and by the existing tensor suite.
            original_run = fusion._run_block_inference
            monkeypatch.setattr(fusion, "_run_block_inference", lambda block, a, s, bias: a)
            for _ in range(200):
                model.f_forward(t, a, s, pair, True)
            assert (status.bias_builds, status.bias_cache_hits) == (1, 199)
            monkeypatch.setattr(fusion, "_run_block_inference", original_run)
            # This changes neither conditioning identity/version nor norm
            # weight pointer. It must invalidate both normalize and biases.
            pointer = model.normalize.weight.data_ptr()
            model.normalize.weight.mul_(1.2)
            model.normalize.bias.add_(0.2)
            assert model.normalize.weight.data_ptr() == pointer
            actual = model.f_forward(t, a, s, pair, True)
            assert (status.bias_builds, status.bias_cache_hits) == (2, 199)
    finally:
        fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)
    with torch.no_grad():
        expected = model.f_forward(t, a, s, pair, True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_cache_can_be_disabled_and_grad_mode_uses_the_original_formulation(model, monkeypatch):
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z = torch.randn(N, N, C_Z)
    monkeypatch.setenv("LIFERNEL_DIFFUSION_PAIR_BIAS_CACHE", "0")
    status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
    with torch.no_grad():
        model.f_forward(t, a, s, z, True)
        model.f_forward(t, a, s, z, True)
    assert status.bias_builds == 2 and status.bias_cache_hits == 0 and status.bias_cache_bytes == 0
    monkeypatch.delenv("LIFERNEL_DIFFUSION_PAIR_BIAS_CACHE")
    a_grad = a.clone().requires_grad_(True)
    out = model.f_forward(t, a_grad, s, z, False)                 # autograd: previous differentiable path, no cache
    out.sum().backward()
    assert a_grad.grad is not None and status.bias_builds == 2
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)


def test_fused_atom_transformer_matches_original(model):
    # CPU: local_pair_bias_attention dispatches to its PyTorch reference (same contract as the Triton kernel)
    nb = math.ceil(N_ATOM / NQ)
    q, c = torch.randn(NS, N_ATOM, C_A), torch.randn(NS, N_ATOM, C_S)
    p = torch.randn(NS, nb, NQ, NK, C_ATOMPAIR)
    with torch.no_grad():
        ref = model.atom_transformer(q, c, p, n_queries=NQ, n_keys=NK)
        status = fusion.install_opendde_diffusion_pair_bias_fusion(model)
        out = model.atom_transformer(q, c, p, n_queries=NQ, n_keys=NK)
        out_b = model.atom_transformer(q, c, p[:1], n_queries=NQ, n_keys=NK)      # pair tensor shared by the samples
        ref_b = None
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(model)
    with torch.no_grad():
        ref_b = model.atom_transformer(q, c, p[:1], n_queries=NQ, n_keys=NK)
    assert status.local_calls == 2 and status.fallbacks == 0
    # the reference rounds the pair bias / probabilities to bf16 where the kernel does: compare at bf16 tolerance
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_b, ref_b, rtol=2e-2, atol=2e-2)


def test_local_attention_reference_contract():
    q = torch.randn(1, 13, 2, 8, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    p = torch.randn(1, 2, 8, 16, 4, dtype=torch.bfloat16)
    w, lnw = torch.randn(2, 4), torch.rand(4) + 0.5
    out = lpa.reference_local_pair_bias_attention(q, k, v, p, w, lnw, eps=1e-5, n_queries=8, n_keys=16)
    assert out.shape == (1, 13, 2, 8) and out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()


def test_installer_skips_models_without_a_diffusion_transformer():
    status = fusion.install_opendde_diffusion_pair_bias_fusion(nn.Linear(2, 2))
    assert status.installed == 0 and status.conditioning_hooks == 0


class _TopModel(nn.Module):
    """Stands in for OpenDDE: one inference forward = one sampling run (here two denoising steps on one pair tensor)."""

    def __init__(self, diffusion):
        super().__init__()
        self.diffusion_module = diffusion

    def forward(self, t, a, s, z_pair):
        self.diffusion_module.f_forward(t, a, s, z_pair, True)
        return self.diffusion_module.f_forward(t, a, s, z_pair, True)


def test_caches_are_released_after_each_inference_forward(model):
    """Multi-seed inference: nothing kept for one forward (bias projection, normalize view, pair reference) may survive
    into the next one, whose trunk would otherwise run with the previous run's ~7 N^2 C still allocated."""
    top = _TopModel(model)
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z_pair = torch.randn(N, N, C_Z)
    with torch.no_grad():
        ref = top(t, a, s, z_pair)
        status = fusion.install_opendde_diffusion_pair_bias_fusion(top)
        out1 = top(t, a, s, z_pair)
        assert (status.bias_builds, status.bias_cache_hits) == (1, 1)     # reused within the forward
        assert status.bias_cache_bytes == 0                                # ... and released when it returned
        out2 = top(t, a, s, z_pair)                                        # same tensor, next forward: rebuilt, not served stale
        assert (status.bias_builds, status.bias_cache_hits) == (2, 2)
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)
    torch.testing.assert_close(out1, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out2, ref, rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        torch.testing.assert_close(top(t, a, s, z_pair), ref)              # uninstalled: original forward back


def test_release_can_be_disabled(model, monkeypatch):
    monkeypatch.setenv("LIFERNEL_DIFFUSION_RELEASE_AFTER_FORWARD", "0")
    top = _TopModel(model)
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z_pair = torch.randn(N, N, C_Z)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(top)
    with torch.no_grad():
        top(t, a, s, z_pair)
        assert status.bias_cache_bytes > 0
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)


def test_diffusion_scope_preserves_input_encoder_and_root_request_lifecycle(model):
    top = _TopModel(model)
    top.input_embedder = DiffusionTransformer(C_A, C_S, C_Z, 1, H)
    outside = top.input_embedder
    original = outside.forward.__func__
    original_children = {name: m.forward.__func__ for name, m in outside.named_modules()}
    a, s, t = torch.randn(NS, N, C_A), torch.randn(NS, N, C_S), torch.randn(NS, 1, C_S)
    z_pair = torch.randn(N, N, C_Z)
    with torch.no_grad():
        expected = top(t, a, s, z_pair)
        status = fusion.install_opendde_diffusion_pair_bias_fusion(top, scope="diffusion")
        assert status.scope == "diffusion" and status.installed == 2
        assert status.merged_weights == 5
        assert outside.forward.__func__ is original
        assert original_children == {name: m.forward.__func__ for name, m in outside.named_modules()}
        first = top(t, a, s, z_pair)
        assert (status.bias_builds, status.bias_cache_hits) == (1, 1)
        assert status.bias_cache_bytes == 0
        second = top(t, a, s, z_pair)
        assert (status.bias_builds, status.bias_cache_hits) == (2, 2)
        assert status.bias_cache_bytes == 0
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)
    torch.testing.assert_close(first, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(second, expected, rtol=1e-4, atol=1e-4)
    assert outside.forward.__func__ is original
    assert "forward" not in vars(top)


def test_default_scope_still_includes_input_encoder(model):
    top = _TopModel(model)
    top.input_embedder = DiffusionTransformer(C_A, C_S, C_Z, 1, H)
    original = top.input_embedder.forward.__func__
    status = fusion.install_opendde_diffusion_pair_bias_fusion(top)
    assert status.scope == "model" and status.installed == 3
    assert top.input_embedder.forward.__func__ is not original
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)
    assert top.input_embedder.forward.__func__ is original


@pytest.mark.parametrize("scope", ["unknown", "diffusion"])
def test_bad_scope_refuses_before_mutating_model(scope):
    model = nn.Linear(2, 2)
    original = model.forward.__func__
    with pytest.raises(ValueError, match="scope"):
        fusion.install_opendde_diffusion_pair_bias_fusion(model, scope=scope)
    assert model.forward.__func__ is original
    assert "forward" not in vars(model)


def test_repeated_installation_rejected_without_stacking_wrappers(model):
    top = _TopModel(model)
    status = fusion.install_opendde_diffusion_pair_bias_fusion(top, scope="diffusion")
    installed = top.forward
    with pytest.raises(RuntimeError, match="already installed"):
        fusion.install_opendde_diffusion_pair_bias_fusion(top, scope="diffusion")
    assert top.forward is installed
    assert top._lifernel_diffusion_pair_bias_status_v1 is status
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)


@pytest.mark.parametrize("scope", ["model", "diffusion"])
def test_diffusion_scope_uninstall_preserves_later_owner_atomically(model, scope):
    top = _TopModel(model)
    fusion.install_opendde_diffusion_pair_bias_fusion(top, scope=scope)
    installed = top.forward
    child_installed = model.diffusion_conditioning.forward
    foreign = lambda *args, **kwargs: None
    top.forward = foreign
    with pytest.raises(RuntimeError, match="ownership changed"):
        fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)
    assert top.forward is foreign
    assert model.diffusion_conditioning.forward is child_installed
    top.forward = installed
    fusion.uninstall_opendde_diffusion_pair_bias_fusion(top)
    assert "forward" not in vars(top)
