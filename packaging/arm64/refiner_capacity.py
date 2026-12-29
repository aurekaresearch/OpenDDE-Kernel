"""Bounded OpenDDE 2 structural refinement for single-card inference.

Only the pair workspace is tiled. Each contraction still includes every key,
and gates, both residuals and the single-track updates retain their order.
No caller storage is used as scratch. No OOM catch or provider retry.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading

import torch
from torch.nn import functional as F

_RECORD = '_opendde_kernel_refiner_capacity'
_STACK_SHA = 'a9634f8f30e72a87a684c594a92f20b32810149483ec83bfa90377c1278d1f58'


@dataclass(frozen=True)
class Tiles:
    channels: int
    rows: int


def plan(n, c, free_bytes):
    # The input to the stack can remain live in its caller. During later
    # blocks the normal route may need a second input, AB, X and input LN.
    plane = n * n * c * 2
    if 5 * plane <= free_bytes * 3 // 4:
        return None
    # Keep two additional pair planes (current and next). Limit the three
    # contraction tiles and individual independent-row copies separately.
    budget = min(4 << 30, max(1, (free_bytes - 2 * plane) // 3))
    channels = max(1, min(c, budget // (6 * n * n)))
    if channels >= 16:
        channels = channels // 16 * 16
    rows = max(1, min(n, (budget // 12) // (n * c * 2)))
    return Tiles(channels, rows)


def _projection(m, inp, start, end):
    return F.linear(inp, m.weight[start:end])


def _contract(m, z, lo, hi, rows):
    n = z.size(0)
    a = z.new_empty((hi - lo, n, n))
    b = torch.empty_like(a)
    for i in range(0, n, rows):
        y = m.layer_norm_in(z[i:i + rows])
        for dest, gate, proj in ((a, m.linear_a_g, m.linear_a_p),
                                 (b, m.linear_b_g, m.linear_b_p)):
            v = torch.sigmoid(_projection(gate, y, lo, hi))
            v.mul_(_projection(proj, y, lo, hi))
            dest[:, i:i + rows].copy_(v.movedim(-1, 0))
            del v
        del y
    if m._outgoing:
        return torch.bmm(a, b.transpose(1, 2))
    return torch.bmm(a.transpose(1, 2), b)


def triangle(m, z, tiles):
    """Split output channels, never K. Reuse the private product after LN."""
    out = torch.empty_like(z)
    for lo in range(0, m.c_hidden, tiles.channels):
        hi = min(lo + tiles.channels, m.c_hidden)
        part = _contract(m, z, lo, hi, tiles.rows)
        out[..., lo:hi].copy_(part.movedim(0, -1))
        del part
    for x, target in zip(z.split(tiles.rows), out.split(tiles.rows), strict=True):
        value = m.linear_z(m.layer_norm_out(target))
        gate = torch.sigmoid(m.linear_g(m.layer_norm_in(x)))
        target.copy_(x + value * gate)
        del value, gate
    return out


def _bias(norm, projection, x, rows):
    # The shared per-head bias is much narrower than the pair activation.
    n = x.shape[0]
    result = x.new_empty((projection.out_features, n, n))
    for i in range(0, n, rows):
        slab = x[i:i + rows].contiguous()
        result[:, i:i + rows].copy_(projection(norm(slab)).movedim(-1, 0))
    return result


def attention(m, z, rows, ending, core):
    """Only independent outer rows are split. Bias spans the full key axis."""
    x = z.transpose(0, 1) if ending else z
    bias = _bias(m.layer_norm, m.linear, x, rows).unsqueeze(0)
    out = torch.empty_like(z)
    dest = out.transpose(0, 1) if ending else out
    for i in range(0, x.shape[0], rows):
        slab = x[i:i + rows].contiguous()
        h = m.layer_norm(slab)
        q, k, v = m.mha._prep_qkv(h, h, apply_scale=False)
        o = core(q, k, v, None, bias)
        dest[i:i + rows].copy_(slab + m.mha._wrap_up(o.transpose(1, 2), h))
        del q, k, v, o, h, slab
    return out


def _suffix(block, s, z, extra, rows):
    # z is a fresh private result of ending attention. Each row is dead
    # immediately after its transition, before the pair-bias projection.
    for slab in z.split(rows):
        slab.add_(block.pair_transition(slab))
    apb = block.attention_pair_bias
    q = apb.layernorm_a(s)
    bias = _bias(apb.layernorm_z, apb.linear_nobias_z, z, rows)
    if extra is not None:
        bias = bias + extra.to(dtype=bias.dtype, device=bias.device)
    bias = apb._align_bias_to_query(bias, q, n_pair_dims=2)
    s = s + apb.attention(q_x=q, kv_x=q, attn_bias=bias)
    return s + block.single_transition(s)


def refine(stack, s, z, extra, tiles, core, observed=None):
    for index, block in enumerate(stack.blocks):
        z = triangle(block.tri_mul_out, z, tiles)
        z = triangle(block.tri_mul_in, z, tiles)
        z = attention(block.tri_att_start, z, tiles.rows, False, core)
        z = attention(block.tri_att_end, z, tiles.rows, True, core)
        s = _suffix(block, s, z, extra, tiles.rows)
        if observed:
            observed(index, s, z)
    return s, z


def _eligible(stack, z):
    if (torch.is_grad_enabled() or type(z) is not torch.Tensor or not z.is_cuda
            or z.dtype != torch.bfloat16 or z.ndim != 3 or z.size(0) != z.size(1)
            or not torch.is_autocast_enabled('cuda')
            or torch.get_autocast_dtype('cuda') != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()
            or torch.distributed.is_initialized()):
        return False
    for b in stack.blocks:
        if (not b.c_s or b.attention_pair_bias.has_s or b.attention_pair_bias.cross_attention_mode
                or any(m.c_hidden != z.size(-1) or m.c_z != z.size(-1)
                       for m in (b.tri_mul_out, b.tri_mul_in))
                or any(not m.starting or m.mha.c_hidden != 32
                       for m in (b.tri_att_start, b.tri_att_end))):
            return False
    return not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in stack.modules())


def _install_diffusion_route(module, owner):
    # Only the efficient transformer consumes this normalization. Move
    # its caller's cast into the existing epoch-aware normalization hook.
    import inspect
    import textwrap
    from types import MethodType
    from opendde.model.modules.diffusion import DiffusionModule
    original = DiffusionModule.f_forward
    file = Path(inspect.getfile(original))
    expected = 'a0e3ab45645ffac0ad34ef6a6285b7d36a93e22a1bb1d23f2886f764e30b3594'
    if (type(module) is not DiffusionModule or 'f_forward' in vars(module)
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected):
        raise RuntimeError('Unreviewed diffusion module owner or source')
    source = textwrap.dedent(inspect.getsource(original))
    anchor = 'self.normalize(z_pair.to(dtype=torch.float32))'
    if source.count(anchor) != 1:
        raise RuntimeError('Unrecognized diffusion normalization')

    def normalize(norm, pair):
        if (getattr(norm.forward, '_can_tile_cast', False)
                and owner == (os.getpid(), threading.get_ident())):
            return norm(pair, _tile_fp32=True)
        return norm(pair.to(dtype=torch.float32))

    namespace = dict(original.__globals__, _normalize_pair=normalize)
    exec(compile(source.replace(anchor, '_normalize_pair(self.normalize, z_pair)'),
                 str(file), 'exec'), namespace)
    return MethodType(namespace['f_forward'], module)


def _install_trunk_release(model, owner):
    # The stock sampler passes None as z_trunk whenever cache['pair_z']
    # exists. Its caller otherwise pins an unused full structural plane.
    import inspect
    import textwrap
    from types import MethodType
    from opendde.model.opendde import OpenDDE
    from opendde_kernel.integrations._capacity.v040_cached_trunk_lifetime_candidate import (
        eligible,
    )
    from opendde_kernel.integrations._capacity.v040_post_diffusion_features_candidate import EXPECTED
    PUBLIC_MAIN = 'dd3f07decd2a35af8d938b05c221eda0f30bc60aa7339fd4549c49bf458f0ffb'
    if type(model) is not OpenDDE or 'main_inference_loop' in vars(model):
        raise RuntimeError('Unreviewed inference owner')
    for name, expected in {**EXPECTED, 'main_inference_loop': PUBLIC_MAIN}.items():
        source = textwrap.dedent(inspect.getsource(getattr(OpenDDE, name)))
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise RuntimeError('Unreviewed sampling boundary: ' + name)
    original = OpenDDE.main_inference_loop
    source = textwrap.dedent(inspect.getsource(original))
    anchor = '    self.run_sample_diffusion_stage('
    if source.count(anchor) != 1:
        raise RuntimeError('Unexpected sampling call count')

    def can_release(self, cache, z, pair_z):
        return (self is model and owner == (os.getpid(), threading.get_ident())
                and self.enable_structural_token_expansion and self.pair_output_space == 'residue'
                and eligible(self, 'inference', cache, z, pair_z, torch, 8 << 30))

    before = """    if _can_release(self, cache, z, pair_z):
        _saved_size = z.numel() * z.element_size()
        _before = torch.cuda.memory_allocated(z.device)
        z = None
        print('OPENDDE_REFINER_RETIRED=', _saved_size, _before - torch.cuda.memory_allocated(pair_z.device), flush=True)
"""
    namespace = dict(original.__globals__, _can_release=can_release)
    exec(compile(source.replace(anchor, before + anchor),
                 '<opendde-kernel-refiner-lifetime>', 'exec'), namespace)
    return MethodType(namespace['main_inference_loop'], model)


def install(model):
    import inspect
    from functools import wraps
    from opendde.model.modules.pairformer import PairformerStack
    from .flashpairformer_attention import flashpairformer_attention_projected as core
    stack = getattr(model, 'structural_token_refiner', None)
    if stack is None:
        return False
    if (type(stack) is not PairformerStack or 'forward' in vars(stack)
            or hasattr(model, _RECORD)
            or hashlib.sha256(Path(inspect.getfile(PairformerStack)).read_bytes()).hexdigest() != _STACK_SHA):
        raise RuntimeError('Unreviewed structural refiner owner or source')
    original = stack.forward
    owner = (os.getpid(), threading.get_ident())

    @wraps(original)
    def forward(s, z, pair_mask, triangle_multiplicative='torch', triangle_attention='torch',
                chunk_size=None, extra_attn_bias=None):
        if (pair_mask is None and owner == (os.getpid(), threading.get_ident())
                and _eligible(stack, z)):
            free = torch.cuda.mem_get_info(z.device)[0]
            available = free + torch.cuda.memory_reserved(z.device) - torch.cuda.memory_allocated(z.device)
            tiles = plan(z.size(0), z.size(-1), available)
            if tiles is not None:
                if chunk_size is not None and chunk_size > 0:
                    tiles = Tiles(tiles.channels, min(tiles.rows, chunk_size))
                print('OPENDDE_REFINER_TILES=' + json.dumps(dict(n=z.size(0), c=z.size(-1),
                      available=available, rows=tiles.rows, channels=tiles.channels)), flush=True)
                def observed(index, single, pair):
                    print('OPENDDE_REFINER_BLOCK=' + json.dumps(dict(index=index,
                          allocated=torch.cuda.memory_allocated(pair.device),
                          peak=torch.cuda.max_memory_allocated(pair.device))), flush=True)
                return refine(stack, s, z, extra_attn_bias, tiles, core, observed)
        return original(s, z, pair_mask, triangle_multiplicative, triangle_attention,
                        chunk_size, extra_attn_bias)

    diffusion = getattr(model, 'diffusion_module', None)
    bound = _install_diffusion_route(diffusion, owner) if diffusion is not None else None
    sample = getattr(model, 'run_sample_diffusion_stage', None)
    end_sampling = None
    loop = None
    if sample is not None:
        if 'run_sample_diffusion_stage' in vars(model):
            raise RuntimeError('Sampling boundary already occupied')
        loop = _install_trunk_release(model, owner)

        @wraps(sample)
        def end_sampling(**kwargs):
            result = sample(**kwargs)
            pair = kwargs['cache']['pair_z']
            release = getattr(model, '_lifernel_diffusion_release_caches_v1', None)
            if (pair is not None and pair.is_cuda and pair.numel() > 1 << 30
                    and not torch.is_grad_enabled() and not model.training
                    and owner == (os.getpid(), threading.get_ident())
                    and callable(release)):
                # No graph can replay after the final denoising step. Wait
                # before dropping the graph's last references to its inputs.
                torch.cuda.synchronize(pair.device)
                before = torch.cuda.memory_allocated(pair.device)
                release()
                print('OPENDDE_REFINER_RELEASE=' + json.dumps(dict(
                      before=before, after=torch.cuda.memory_allocated(pair.device))), flush=True)
            return result

    stack.forward = forward
    if end_sampling is not None:
        model.run_sample_diffusion_stage = end_sampling
        model.main_inference_loop = loop
    if bound is not None:
        diffusion.f_forward = bound
    setattr(model, _RECORD, (stack, forward, diffusion, bound, end_sampling, loop))
    return True


def uninstall(model):
    stack, expected, diffusion, bound, end_sampling, loop = getattr(model, _RECORD)
    if loop is not None and vars(model).get('main_inference_loop') is not loop:
        raise RuntimeError('Inference loop owner changed')
    if end_sampling is not None and vars(model).get('run_sample_diffusion_stage') is not end_sampling:
        raise RuntimeError('Sampling owner changed')
    if bound is not None and vars(diffusion).get('f_forward') is not bound:
        raise RuntimeError('Diffusion owner changed')
    if vars(stack).get('forward') is not expected:
        raise RuntimeError('Structural refiner owner changed')
    if bound is not None:
        del diffusion.f_forward
    if end_sampling is not None:
        del model.run_sample_diffusion_stage
        del model.main_inference_loop
    del stack.forward
    delattr(model, _RECORD)


def norm_for_projection(original, z, dtype, tile_bytes=128 << 20):
    """Fuse the projection's input cast with the channels-first copy.

    Every independent row is normalized in FP32, then
    rounded once to the same dtype used by _inference_token_biases.
    """
    n, m, c = z.shape
    rows = max(1, tile_bytes // (m * c * 4))
    channels = torch.empty((c, n, m), device=z.device, dtype=dtype)
    for i in range(0, n, rows):
        channels[:, i:i + rows].copy_(original(z[i:i + rows].float()).permute(2, 0, 1))
    return channels.permute(1, 2, 0)
