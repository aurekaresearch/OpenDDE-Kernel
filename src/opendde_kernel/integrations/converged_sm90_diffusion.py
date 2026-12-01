"""Instance-local OpenDDE diffusion fusions shared by training and inference.

Token-level ``DiffusionTransformer`` forwards are replaced (without editing OpenDDE) by a forward that

* projects the pair bias of ALL layers at once -- one bf16 GEMM ``[L*H, C] x [C, N*N]`` straight into the head-major
  ``[L, H, N, N]`` layout the attention kernels consume (OpenDDE's own "efficient fusion" runs one 1x1 convolution per
  layer per step and re-casts the whole normalised pair tensor to bf16 24 times per step);
* keeps that projection for the WHOLE sampling run: the pair conditioning does not depend on the noise level, so the
  biases of the 200 denoising steps are identical.  A hook on ``DiffusionConditioning.forward`` tracks the identity and
  version of the pair tensor it hands out; the cache is rebuilt whenever that changes (new job, new sample batch, in-place
  edit), never from a content hash, and never needs a device synchronisation;
* runs the attention core directly in the autocast dtype: OpenDDE's ``_attention`` casts q/k/v/bias to fp32 and autocast
  immediately casts them back to bf16 -- six full copies per call that carry no information.

Local (atom) transformers keep the original forward (they pass ``n_queries``/``n_keys``).  Under autograd the previous
(differentiable, uncached) formulation is kept so training is unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import MethodType
from typing import Any

from opendde_kernel.ops.diffusion_pair_bias import diffusion_pair_bias_projection


def _version(tensor: Any) -> int | None:
    # Inference-mode tensors deliberately do not expose a version counter.
    # Such inputs are usable, but not eligible for mutation-sensitive caching.
    try:
        return int(tensor._version)
    except RuntimeError as error:
        if "Inference tensors do not track version counter" not in str(error):
            raise
        return None


def _tensor_signature(tensor: Any) -> tuple:
    return (id(tensor), tensor.data_ptr(), _version(tensor), tuple(tensor.shape),
            tuple(tensor.stride()), tensor.storage_offset(), tensor.dtype, str(tensor.device))


def _inference_forward(module: Any) -> bool:
    from opendde_kernel.execution_mode import inference_only_module_call

    # Checkpoint's first no-grad forward is not inference. A caller can
    # explicitly declare inference even if a standalone module is in train mode.
    return inference_only_module_call(module)


@dataclass
class DiffusionFusionStatus:
    installed: int = 0
    calls: int = 0
    fallbacks: int = 0
    conditioning_hooks: int = 0        # DiffusionConditioning forwards tracked (enables the per-run bias cache)
    normalize_hooks: int = 0           # DiffusionModule.normalize wrapped (its output is reused across the steps too)
    merged_weights: int = 0            # token blocks whose projections run as merged pre-cast GEMMs
    local_calls: int = 0               # atom (local-window) transformer calls served by the Triton local-attention kernel
    graphs_captured: int = 0           # CUDA graphs captured (one per transformer x input shape x pair epoch)
    graph_replays: int = 0
    graph_failures: int = 0            # captures that failed (that transformer then runs eagerly)
    eager_calls: int = 0               # fused calls run without a graph (first sighting of a shape/epoch, or graphs off)
    bias_builds: int = 0               # how many times the all-layer pair bias was (re)computed
    bias_cache_hits: int = 0           # steps served from the cached projection
    bias_cache_bytes: int = 0          # size of the live cache
    pair_view_memo: dict[str, int] | None = None
    workspace_releases: int = 0
    workspace_release_last: dict[str, int] | None = None
    release_workspace: Any = field(default=None, repr=False, compare=False)


class _PairEpoch:
    """Identity/version of the pair tensor the diffusion conditioning currently hands out."""

    def __init__(self) -> None:
        self.epoch = 0
        self._last: tuple[int, int] | None = None
        self._pair: Any = None             # strong reference: the id above cannot be recycled while we hold it

    def observe(self, pair: Any) -> None:
        if pair is None:
            return
        version = _version(pair)
        key = (id(pair), version)
        if version is None:
            self._last = None
            self._pair = pair
            self.epoch += 1
            return
        if key != self._last:
            self._last = key
            self._pair = pair
            self.epoch += 1


def _local_kernel_enabled() -> bool:
    return os.environ.get("LIFERNEL_DIFFUSION_LOCAL_ATTENTION", "1").strip().lower() not in ("0", "off", "false", "no")


def _graphs_enabled() -> bool:
    return os.environ.get("LIFERNEL_DIFFUSION_CUDA_GRAPH", "1").strip().lower() not in ("0", "off", "false", "no")


class _GraphRunner:
    """A captured CUDA graph of one fused transformer forward for fixed input shapes.

    The whole 24-block step is ~400 small kernels; eager PyTorch/Triton launch overhead is longer than the GPU work, so the
    step is replayed as a graph: inputs are copied into static buffers, the output is cloned out.  Captured after two warm-up
    runs on a side stream (Triton compilation, cuDNN plans); everything referenced from the graph (cached biases, merged
    weights) is held by the owner, so its addresses stay valid.
    """

    def __init__(self, fn: Any, inputs: tuple) -> None:
        import torch

        self.device = inputs[0].device
        with torch.cuda.device(self.device):
            self.static_in = tuple(t.detach().clone().contiguous() for t in inputs)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    fn(*self.static_in)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_out = fn(*self.static_in)

    def __call__(self, *inputs: Any) -> Any:
        import torch

        with torch.cuda.device(self.device):
            for dst, src in zip(self.static_in, inputs):
                dst.copy_(src)
            self.graph.replay()
            return self.static_out.clone()


def _graph_key(*tensors: Any) -> tuple:
    import torch

    return tuple((tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device)) for t in tensors) + (
        bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
        bool(torch.backends.cuda.matmul.allow_tf32))


def _run_graphed(graphs: dict, status: Any, key: tuple, fn: Any, inputs: tuple) -> Any:
    """Replay (or capture, or -- after a failure -- run eagerly) ``fn(*inputs)``; at most 8 graphs are kept per transformer."""
    import torch

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    if (graphs.get("disabled") or not _graphs_enabled() or not inputs[0].is_cuda
            or not ew.enabled() or any(not t.is_contiguous() for t in inputs)):
        status.eager_calls += 1                             # graphs wrap only the fused stages (no model modules inside a capture)
        return fn(*inputs)
    runner = graphs.get(key)
    if runner is None:
        seen = graphs.setdefault("_seen", {})
        seen[key] = seen.get(key, 0) + 1
        if seen[key] < 2:                                   # capture only a shape/epoch that recurs (never thrash on one-offs)
            status.eager_calls += 1
            return fn(*inputs)
        try:
            runner = _GraphRunner(fn, inputs)
        except RuntimeError as error:
            # Only an explicitly non-capturable operation can decline safely.
            # Numerical, memory-access, and ordinary programming errors surface.
            message = str(error).lower()
            capture_refusal = any(text in message for text in (
                "not permitted when stream is capturing", "operation not permitted when stream is capturing",
                "not allowed during capture", "not supported during capture", "cuda graph capture is not supported",
            ))
            if not capture_refusal:
                raise
            graphs["disabled"] = True
            status.graph_failures += 1
            status.eager_calls += 1
            torch.cuda.synchronize(inputs[0].device)
            return fn(*inputs)
        if sum(1 for k in graphs if isinstance(k, tuple)) >= 8:
            graphs.pop(next(k for k in graphs if isinstance(k, tuple)))
        graphs[key] = runner
        status.graphs_captured += 1
    status.graph_replays += 1
    return runner(*inputs)


def _cache_mode() -> str:
    return os.environ.get("LIFERNEL_DIFFUSION_PAIR_BIAS_CACHE", "auto").strip().lower()


def _project_all_biases(
    module: Any,
    pair: Any,
    *,
    pair_is_normalized: bool,
) -> Any:
    import torch

    projection_weights = torch.stack(
        [
            block.attention_pair_bias.linear_nobias_z.weight
            for block in module.blocks
        ],
        dim=0,
    )
    norm_weights = torch.stack(
        [block.attention_pair_bias.layernorm_z.weight for block in module.blocks],
        dim=0,
    )
    eps_values = {
        float(block.attention_pair_bias.layernorm_z.eps)
        for block in module.blocks
    }
    if len(eps_values) != 1:
        raise ValueError("diffusion pair LayerNorm eps must be shared")
    return diffusion_pair_bias_projection(
        pair,
        projection_weights,
        norm_weights,
        eps=eps_values.pop(),
        pair_is_normalized=pair_is_normalized,
    )


def _layer_bias(all_biases: Any, layer_index: int, batch_dims: int) -> Any:
    # Primitive layout is [L, H, *batch, Q, K].  Attention consumes
    # [*batch, H, Q, K].
    bias = all_biases[layer_index]
    if batch_dims:
        bias = bias.movedim(0, batch_dims)
    return bias


def _bias_dtype(z: Any) -> Any:
    """The dtype OpenDDE's own path produces for the pair bias: the autocast dtype when autocast is on, else z's."""
    import torch

    if z.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return z.dtype


def _inference_token_biases(module: Any, z: Any, *, efficient: bool, extra_attn_bias: Any) -> Any:
    """All-layer pair bias ``[L, H, N, N]`` (contiguous, bias dtype) for a token-level call without batch dims.

    ``efficient`` (OpenDDE ``enable_efficient_fusion``): ``z`` is the scale-free normalised pair tensor, channels first
    ``[C, N, N]`` fp32; each layer's LayerNorm scale is folded into its projection exactly as OpenDDE folds it before its
    1x1 convolution, and the L*H projections run as ONE GEMM whose result is already head-major.  Otherwise ``z`` is the
    raw pair tensor ``[N, N, C]`` and each layer's own LayerNorm + projection modules are run once (the per-step formula,
    evaluated once per run).  ``extra_attn_bias`` (``[N, N]`` / ``[1, N, N]``) is added in the bias dtype as OpenDDE does.
    """
    import torch

    blocks = module.blocks
    dtype = _bias_dtype(z)
    heads = blocks[0].attention_pair_bias.n_heads
    if efficient:
        channels, n_q, n_k = z.shape
        weight = torch.cat(
            [
                (block.attention_pair_bias.linear_nobias_z.weight * block.attention_pair_bias.layernorm_z.weight[None, :])
                for block in blocks
            ],
            dim=0,
        )                                                           # [L*H, C] fp32, folded like F.conv2d(z, weight) in OpenDDE
        with torch.autocast("cuda", enabled=False):
            pair = z.reshape(channels, n_q * n_k).to(dtype)         # one cast of the normalised pair tensor (OpenDDE: one per layer)
            biases = torch.matmul(weight.to(dtype), pair)           # [L*H, N*N] bf16 x bf16 -> fp32 accumulate -> bias dtype
        biases = biases.view(len(blocks), heads, n_q, n_k)
    else:
        n_q, n_k, _ = z.shape
        biases = torch.empty(len(blocks), heads, n_q, n_k, dtype=dtype, device=z.device)
        for index, block in enumerate(blocks):
            apb = block.attention_pair_bias
            layer = apb.linear_nobias_z(apb.layernorm_z(z))          # [N, N, H] in the bias dtype (autocast) -- OpenDDE's per-step op
            biases[index].copy_(layer.permute(2, 0, 1))
    if extra_attn_bias is not None:
        extra = extra_attn_bias
        while extra.dim() < 2:
            extra = extra.unsqueeze(0)
        extra = extra.reshape(-1, n_q, n_k)
        if extra.shape[0] != 1:
            raise ValueError("extra_attn_bias with batch dims")
        biases.add_(extra.to(dtype=dtype, device=biases.device).unsqueeze(0))   # bf16 add, as `bias + extra.to(bias.dtype)`
    return biases


class _TokenBlockWeights:
    """Merged projection weights of one token DiffusionTransformerBlock in the GEMM dtype.

    Autocast re-casts every fp32 weight to bf16 on every call in inference (its cast cache only covers leaves that require
    grad), ~500 extra kernels per step; and the four attention projections, the two adaLN projections, the two gates and
    the two transition projections each read the same activation.  The weights are cast once and concatenated so one GEMM
    serves each group; column j of a merged GEMM is the same bf16 x bf16 -> fp32 dot product as the separate Linear.
    """

    __slots__ = (
        "D",
        "H",
        "b_ada1",
        "b_ada2",
        "b_adakv",
        "b_gate",
        "b_qg",
        "b_qkvg",
        "c_a",
        "cross",
        "dtype",
        "n_ff",
        "signature",
        "w_ada1",
        "w_ada2",
        "w_adakv",
        "w_ff",
        "w_ffo",
        "w_gate",
        "w_kv",
        "w_o",
        "w_qg",
        "w_qkvg",
    )

    def __init__(self, block: Any, dtype: Any) -> None:
        import torch

        apb = block.attention_pair_bias
        attn = apb.attention
        ctb = block.conditioned_transition_block
        ada1, ada2 = apb.layernorm_a, ctb.adaln
        self.dtype = dtype
        self.H, self.D = attn.num_heads, attn.c_hidden
        self.c_a = attn.linear_q.weight.shape[1]
        hd = self.H * self.D
        zeros = lambda n: torch.zeros(n, dtype=torch.float32, device=attn.linear_q.weight.device)
        cast = lambda t: t.detach().to(dtype).contiguous()
        self.cross = bool(getattr(apb, "cross_attention_mode", False))
        self.w_qkvg = self.b_qkvg = self.w_qg = self.b_qg = self.w_kv = self.w_adakv = self.b_adakv = None
        with torch.no_grad():
            if self.cross:
                self.w_qg = cast(torch.cat([attn.linear_q.weight, attn.linear_g.weight], 0))
                self.b_qg = cast(torch.cat([attn.linear_q.bias, zeros(hd)]))
                self.w_kv = cast(torch.cat([attn.linear_k.weight, attn.linear_v.weight], 0))
                adakv = apb.layernorm_kv
                self.w_adakv = cast(torch.cat([adakv.linear_s.weight, adakv.linear_nobias_s.weight], 0))
                self.b_adakv = cast(torch.cat([adakv.linear_s.bias, zeros(self.c_a)]))
            else:
                self.w_qkvg = cast(torch.cat([attn.linear_q.weight, attn.linear_k.weight, attn.linear_v.weight, attn.linear_g.weight], 0))
                self.b_qkvg = cast(torch.cat([attn.linear_q.bias, zeros(3 * hd)]))
            self.w_o = cast(attn.linear_o.weight)
            self.w_ada1 = cast(torch.cat([ada1.linear_s.weight, ada1.linear_nobias_s.weight], 0))
            self.b_ada1 = cast(torch.cat([ada1.linear_s.bias, zeros(self.c_a)]))
            self.w_ada2 = cast(torch.cat([ada2.linear_s.weight, ada2.linear_nobias_s.weight], 0))
            self.b_ada2 = cast(torch.cat([ada2.linear_s.bias, zeros(self.c_a)]))
            self.w_gate = cast(torch.cat([apb.linear_a_last.weight, ctb.linear_s.weight], 0))
            self.b_gate = cast(torch.cat([apb.linear_a_last.bias, ctb.linear_s.bias]))
            self.w_ff = cast(torch.cat([ctb.linear_nobias_a1.weight, ctb.linear_nobias_a2.weight], 0))
            self.w_ffo = cast(ctb.linear_nobias_b.weight)
        self.n_ff = ctb.linear_nobias_a1.weight.shape[0]
        self.signature = _block_param_signature(block)


_TOKEN_BLOCK_PARAMS = (
    "attention_pair_bias.attention.linear_q", "attention_pair_bias.attention.linear_k", "attention_pair_bias.attention.linear_v",
    "attention_pair_bias.attention.linear_g", "attention_pair_bias.attention.linear_o", "attention_pair_bias.layernorm_a.linear_s",
    "attention_pair_bias.layernorm_a.linear_nobias_s", "attention_pair_bias.linear_a_last", "conditioned_transition_block.adaln.linear_s",
    "conditioned_transition_block.adaln.linear_nobias_s", "conditioned_transition_block.linear_nobias_a1",
    "conditioned_transition_block.linear_nobias_a2", "conditioned_transition_block.linear_nobias_b", "conditioned_transition_block.linear_s",
)


def _block_param_signature(block: Any) -> tuple:
    sig = []
    paths = _TOKEN_BLOCK_PARAMS
    if getattr(block.attention_pair_bias, "cross_attention_mode", False):
        paths = paths + ("attention_pair_bias.layernorm_kv.linear_s", "attention_pair_bias.layernorm_kv.linear_nobias_s")
    for path in paths:
        mod = block
        for part in path.split("."):
            mod = getattr(mod, part)
        for t in (mod.weight, getattr(mod, "bias", None)):
            if t is not None:
                    sig.append(_tensor_signature(t))
    return tuple(sig)


def _token_block_fusable(block: Any) -> bool:
    apb = getattr(block, "attention_pair_bias", None)
    ctb = getattr(block, "conditioned_transition_block", None)
    if apb is None or ctb is None or not getattr(apb, "has_s", False):
        return False
    try:
        attn = apb.attention
        if getattr(apb, "cross_attention_mode", False) and apb.layernorm_kv.linear_nobias_s.bias is not None:
            return False
        return (attn.linear_q.bias is not None and attn.linear_g is not None and attn.linear_k.bias is None
                and attn.linear_v.bias is None and attn.linear_g.bias is None and attn.linear_o.bias is None
                and apb.layernorm_a.linear_nobias_s.bias is None and ctb.adaln.linear_nobias_s.bias is None
                and ctb.linear_nobias_a1.bias is None and ctb.linear_nobias_a2.bias is None and ctb.linear_nobias_b.bias is None
                and apb.linear_a_last.bias is not None and ctb.linear_s.bias is not None)
    except AttributeError:
        return False


def _token_block_weights(block: Any, dtype: Any) -> _TokenBlockWeights:
    cached = getattr(block, "_lifernel_fused_weights", None)
    if cached is None or cached.dtype != dtype or cached.signature != _block_param_signature(block):
        cached = _TokenBlockWeights(block, dtype)
        object.__setattr__(block, "_lifernel_fused_weights", cached)
    return cached


def _gemm_dtype(a: Any) -> Any:
    import torch

    if a.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return a.dtype


def _adaln(ada: Any, a: Any, s: Any, w_s: Any, b_s: Any, dtype: Any, out_dtype: Any = None) -> Any:
    """AdaptiveLayerNorm: sigmoid(linear_s(LN(s))) * LN(a) + linear_nobias_s(LN(s)), the two s-projections as one GEMM.

    Returns the result in ``out_dtype`` (default: the GEMM dtype, since its usual consumers are projections; OpenDDE's own
    value is fp32 -- ask for it when the result feeds another LayerNorm).  With the fused element-wise stages the two
    LayerNorms and the gate/shift chain are three Triton kernels; otherwise the model's own LayerNorm modules run.
    """
    import torch
    import torch.nn.functional as F

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    out_dtype = dtype if out_dtype is None else out_dtype
    if ew.enabled() and a.is_cuda:
        ln_s = ada.layernorm_s
        y = F.linear(ew.layernorm_cast(s, ln_s.weight, float(ln_s.eps), dtype), w_s, b_s)
        return ew.adaln(a, y, float(ada.layernorm_a.eps), out_dtype)
    x = ada.layernorm_a(a)
    y = F.linear(ada.layernorm_s(s).to(dtype), w_s, b_s)
    c = y.shape[-1] // 2
    return (torch.sigmoid(y[..., :c]) * x + y[..., c:]).to(out_dtype)


def _projections(block: Any, w: Any, a: Any, s: Any) -> tuple:
    """(q, k, v, g) rows ``[.., N, H*D]`` of one block: one GEMM, or two in cross-attention mode (separate k/v AdaLN)."""
    import torch
    import torch.nn.functional as F

    apb = block.attention_pair_bias
    hd = w.H * w.D
    if w.cross:
        # OpenDDE: a = layernorm_a(a, s); kv = layernorm_kv(a, s) -- the k/v AdaLN normalises the ALREADY normalised stream (fp32)
        x32 = _adaln(apb.layernorm_a, a, s, w.w_ada1, w.b_ada1, w.dtype, out_dtype=torch.float32)
        xkv = _adaln(apb.layernorm_kv, x32, s, w.w_adakv, w.b_adakv, w.dtype)
        qg = F.linear(x32.to(w.dtype), w.w_qg, w.b_qg)
        kv = F.linear(xkv, w.w_kv)
        return qg[..., :hd], kv[..., :hd], kv[..., hd:], qg[..., hd:]
    x = _adaln(apb.layernorm_a, a, s, w.w_ada1, w.b_ada1, w.dtype)
    qkvg = F.linear(x, w.w_qkvg, w.b_qkvg)
    return qkvg[..., :hd], qkvg[..., hd:2 * hd], qkvg[..., 2 * hd:3 * hd], qkvg[..., 3 * hd:]


def _block_tail(block: Any, w: Any, a: Any, s: Any, o: Any, g: Any) -> Any:
    """Gating, output projection, adaLN-Zero gate + residual, ConditionedTransitionBlock -- shared by both block kinds.
    ``o``: attention output rows ``[.., N, H*D]``; ``g``: the gate projection rows (a slice of the merged GEMM output)."""
    import torch
    import torch.nn.functional as F

    from opendde_kernel.ops import diffusion_block_elementwise as ew

    ctb = block.conditioned_transition_block
    dtype, c_a = w.dtype, w.c_a
    identity = type(block.residual_path).__name__ == "Identity"
    fused = ew.enabled() and a.is_cuda and identity
    gates = F.linear(s.to(dtype), w.w_gate, w.b_gate)                           # [*, N, 2*c_a]: linear_a_last | transition.linear_s
    if fused:
        o = F.linear(ew.gated(o, g), w.w_o)
        attention_output = ew.gate_residual(gates[..., :c_a], o, a)
        x = _adaln(ctb.adaln, attention_output, s, w.w_ada2, w.b_ada2, dtype)
        b = ew.swiglu(F.linear(x, w.w_ff))
        return ew.gate_residual(gates[..., c_a:], F.linear(b, w.w_ffo), attention_output)
    o = F.linear(o * torch.sigmoid(g), w.w_o)
    update = torch.sigmoid(gates[..., :c_a]) * o
    attention_output = block.residual_path(update) + a
    x = _adaln(ctb.adaln, attention_output, s, w.w_ada2, w.b_ada2, dtype)
    ff = F.linear(x, w.w_ff)
    b = F.silu(ff[..., :w.n_ff]) * ff[..., w.n_ff:]
    transition = torch.sigmoid(gates[..., c_a:]) * F.linear(b, w.w_ffo)
    return block.residual_path(transition) + attention_output


def _run_block_inference(block: Any, a: Any, s: Any, bias: Any) -> Any:
    """One token-level DiffusionTransformerBlock: OpenDDE's math with merged projections and no fp32 round trips.

    Mixed precision follows autocast exactly: LayerNorms run through the model's own modules (fp32), every projection is a
    bf16 x bf16 -> fp32-accumulate GEMM of the bf16-rounded activation, gates/products/residuals keep PyTorch's promotion
    (the residual stream ``a`` stays fp32).
    """
    import math

    import torch.nn.functional as F

    apb = block.attention_pair_bias
    w = _token_block_weights(block, _gemm_dtype(a))
    H, D = w.H, w.D
    hd = H * D
    q, k, v, g = _projections(block, w, a, s)                                     # [*, N, H*D] rows of the merged GEMM(s)
    lead = q.shape[:-1]
    q = q.view(*lead, H, D).transpose(-2, -3) / math.sqrt(D)                      # Attention._prep_qkv: bf16(q / sqrt(D))
    k = k.view(*lead, H, D).transpose(-2, -3)
    v = v.view(*lead, H, D).transpose(-2, -3)
    attn_bias = apb._align_bias_to_query(bias, a, n_pair_dims=2)                     # [1, H, N, N] shared by the samples
    if attn_bias.dtype != q.dtype:
        attn_bias = attn_bias.to(q.dtype)
    o = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=attn_bias, scale=1.0)
    o = o.transpose(-2, -3).reshape(*lead, hd)                                   # [*, N, H*D]
    return _block_tail(block, w, a, s, o, g)


def _local_block_fusable(block: Any) -> bool:
    if not _token_block_fusable(block):
        return False
    apb = block.attention_pair_bias
    ln = getattr(apb, "layernorm_z", None)
    lin = getattr(apb, "linear_nobias_z", None)
    return (ln is not None and lin is not None and getattr(lin, "bias", None) is None
            and getattr(ln, "bias", None) is None and not getattr(ln, "create_offset", False)
            and getattr(ln, "weight", None) is not None and lin.weight.dim() == 2)


def _run_block_inference_local(block: Any, a: Any, s: Any, p: Any, n_queries: int, n_keys: int) -> Any:
    """One AtomTransformer block (local windows, pair bias from the dense atom-pair tensor ``p``) -- see
    :mod:`opendde_kernel.ops.local_pair_bias_attention`.  ``a, s: [NS, N_atom, c]``, ``p: [NS | 1, n_blocks, nq, nk, C]``."""

    from opendde_kernel.ops.local_pair_bias_attention import local_pair_bias_attention

    apb = block.attention_pair_bias
    w = _token_block_weights(block, _gemm_dtype(a))
    H, D = w.H, w.D
    hd = H * D
    ns, n_atom = a.shape[0], a.shape[1]
    q, k, v, g = _projections(block, w, a, s)
    o = local_pair_bias_attention(q.view(ns, n_atom, H, D), k.view(ns, n_atom, H, D), v.view(ns, n_atom, H, D), p,
                                  apb.linear_nobias_z.weight, apb.layernorm_z.weight, eps=float(apb.layernorm_z.eps),
                                  n_queries=n_queries, n_keys=n_keys)                   # [NS, N_atom, H, D] (q scaled in-kernel)
    return _block_tail(block, w, a, s, o.reshape(ns, n_atom, hd), g)


def _run_block_inference_modules(block: Any, a: Any, s: Any, bias: Any) -> Any:
    """Same as :func:`_run_block_inference` through the model's own Linear modules (blocks with an unexpected layout)."""
    import torch
    import torch.nn.functional as F

    apb = block.attention_pair_bias
    if apb.has_s:
        query = apb.layernorm_a(a=a, s=s)
    else:
        query = apb.layernorm_a(a)
    if apb.cross_attention_mode:
        if apb.has_s:
            key_value = apb.layernorm_kv(a=a, s=s)
        else:
            key_value = apb.layernorm_kv(a)
    else:
        key_value = query
    attention = apb.attention
    q, k, v = attention._prep_qkv(q_x=query, kv_x=key_value, apply_scale=True)
    attn_bias = apb._align_bias_to_query(bias, query, n_pair_dims=2)
    if attn_bias.dtype != q.dtype:
        attn_bias = attn_bias.to(q.dtype)
    o = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=attn_bias, scale=1.0)
    update = attention._wrap_up(o.transpose(-2, -3), query)
    if apb.has_s:
        update = torch.sigmoid(apb.linear_a_last(s)) * update
    attention_output = block.residual_path(update) + a
    transition = block.conditioned_transition_block(a=attention_output, s=s)
    return block.residual_path(transition) + attention_output


def _run_block(
    block: Any,
    a: Any,
    s: Any,
    bias: Any,
    extra_attn_bias: Any,
) -> Any:
    apb = block.attention_pair_bias
    if apb.has_s:
        query = apb.layernorm_a(a=a, s=s)
    else:
        query = apb.layernorm_a(a)
    if apb.cross_attention_mode:
        if apb.has_s:
            key_value = apb.layernorm_kv(a=a, s=s)
        else:
            key_value = apb.layernorm_kv(a)
    else:
        key_value = query

    if extra_attn_bias is not None:
        extra = extra_attn_bias
        while len(extra.shape) < len(bias.shape) - 1:
            extra = extra.unsqueeze(0)
        if len(extra.shape) == len(bias.shape) - 1:
            extra = extra.unsqueeze(-3)
        bias = bias + extra.to(dtype=bias.dtype, device=bias.device)
    bias = apb._align_bias_to_query(bias, query, n_pair_dims=2)
    update = apb.attention(q_x=query, kv_x=key_value, attn_bias=bias)
    if apb.has_s:
        import torch

        update = torch.sigmoid(apb.linear_a_last(s)) * update
    attention_output = block.residual_path(update) + a
    transition = block.conditioned_transition_block(a=attention_output, s=s)
    return block.residual_path(transition) + attention_output


def _weights_signature(module: Any) -> tuple:
    return tuple(
        _tensor_signature(w)
        for block in module.blocks
        for w in (block.attention_pair_bias.linear_nobias_z.weight, block.attention_pair_bias.layernorm_z.weight)
    )


def _cache_allowed(bytes_needed: int, device: Any) -> bool:
    import torch

    mode = _cache_mode()
    if mode in ("0", "off", "false", "no"):
        return False
    if mode in ("1", "on", "true", "yes"):
        return True
    if device.type != "cuda":
        return True
    total = torch.cuda.get_device_properties(device).total_memory
    return bytes_needed <= total // 4                               # auto: at most a quarter of the device


def _release_owned_inference_workspace(
    norm_caches: list[dict], token_caches: list[tuple[dict, dict]],
    min_bytes: int, status: DiffusionFusionStatus, torch: Any,
) -> dict[str, int] | None:
    """Release only request-specific caches, never model weights or local graphs."""
    bytes_by_kind = {"normalized_pair_bytes": 0, "token_bias_bytes": 0}
    device = None
    targets = []
    for kind, pairs, key in (
        ("normalized_pair_bytes", [(cache, None) for cache in norm_caches], "view"),
        ("token_bias_bytes", token_caches, "biases"),
    ):
        for cache, graphs in pairs:
            tensor = cache.get(key)
            if tensor is None:
                continue
            if not tensor.is_cuda or (device is not None and device != tensor.device):
                return None
            device = tensor.device
            bytes_by_kind[kind] += tensor.numel() * tensor.element_size()
            targets.append((cache, graphs))
            del tensor
    if device is None or sum(bytes_by_kind.values()) < min_bytes:
        return None
    before = torch.cuda.memory_allocated(device)
    for cache, graphs in targets:
        # Drop captured references before invalidating the buffers they use.
        if graphs is not None:
            graphs.clear()
        cache.clear()
    after = torch.cuda.memory_allocated(device)
    record = dict(bytes_by_kind, before_allocated=before, after_allocated=after,
                  released_allocated=before - after)
    status.bias_cache_bytes = 0
    status.workspace_releases += 1
    status.workspace_release_last = record
    return record


def install_opendde_diffusion_pair_bias_fusion(
    model: Any, *, p1_pair_view_max_tokens: int | None = None,
    p1_release_workspace_min_bytes: int | None = None,
) -> DiffusionFusionStatus:
    """Replace compatible token-transformer forwards without editing OpenDDE.

    Local atom transformers retain their original forward because they pass
    ``n_queries``/``n_keys``.  The token path is accepted only when every block
    exposes the exact semantic components used below; otherwise it fails
    closed to the original implementation.
    """

    import torch
    from torch.utils.checkpoint import checkpoint

    previous = getattr(model, "_lifernel_diffusion_pair_bias_status_v1", None)
    if previous is not None:
        return previous
    status = DiffusionFusionStatus()
    norm_caches: list[dict] = []
    token_caches: list[tuple[dict, dict]] = []
    if p1_release_workspace_min_bytes is not None:
        if type(p1_release_workspace_min_bytes) is not int or p1_release_workspace_min_bytes <= 0:
            raise ValueError("P1 diffusion workspace release requires a positive byte threshold")

        def release_workspace() -> dict[str, int] | None:
            if model.training or torch.is_grad_enabled():
                return None
            return _release_owned_inference_workspace(
                norm_caches, token_caches, p1_release_workspace_min_bytes, status, torch,
            )

        status.release_workspace = release_workspace
    pair_view_memo = None
    if p1_pair_view_max_tokens is not None:
        if type(p1_pair_view_max_tokens) is not int or p1_pair_view_max_tokens <= 0:
            raise ValueError("P1 pair-view memo requires a positive integer token limit")
        from opendde_kernel.integrations.p1_pair_view_memo import P1PairViewMemo

        pair_view_memo = P1PairViewMemo.install(model, p1_pair_view_max_tokens, torch)
        if pair_view_memo is not None:
            status.pair_view_memo = pair_view_memo.stats
            object.__setattr__(model, "_lifernel_p1_pair_view_memo", pair_view_memo)
    patches: list[tuple[Any, Any]] = []
    epoch = _PairEpoch()
    # the pair tensor every denoising step derives its pair bias from: track its identity so the bias can be reused
    for module in model.modules():
        if type(module).__name__ != "DiffusionConditioning":
            continue
        original_cond = module.forward

        def cond_forward(module_self: Any, *args: Any, _original=original_cond, _epoch=epoch, **kwargs: Any):
            out = _original(*args, **kwargs)
            if isinstance(out, tuple) and len(out) == 2:
                _epoch.observe(out[1])
            return out

        module.forward = MethodType(cond_forward, module)
        patches.append((module, original_cond))
        status.conditioning_hooks += 1

    # OpenDDE's f_forward recomputes `normalize(z_pair.float())` and its channels-first copy every step.  normalize is only
    # called there; hand back the previous result (as a view whose channels-first permutation is already contiguous, so the
    # following `.contiguous()` is free) while the pair epoch, shape and dtype are unchanged.
    for module in model.modules():
        if type(module).__name__ != "DiffusionModule" or status.conditioning_hooks == 0:
            continue
        norm = getattr(module, "normalize", None)
        if norm is None or not callable(getattr(norm, "forward", None)):
            continue
        original_norm = norm.forward
        norm_cache: dict[str, Any] = {}
        if status.release_workspace is not None:
            norm_caches.append(norm_cache)

        def norm_forward(norm_self: Any, z: Any, *, _original=original_norm, _epoch=epoch, _cache=norm_cache, _status=status, _pair_view=pair_view_memo):
            if not _inference_forward(norm_self) or z.dim() != 3 or _version(z) is None:
                return _original(z)
            if _pair_view is not None:
                view = _pair_view.lookup_or_compute(norm_self, z, _original)
                if view is not None:
                    _cache.clear()
                    return view
            weight = getattr(norm_self, "weight", None)
            bias = getattr(norm_self, "bias", None)
            key = (_epoch.epoch, _tensor_signature(z),
                   _tensor_signature(weight) if weight is not None else None,
                   _tensor_signature(bias) if bias is not None else None,
                   getattr(norm_self, "eps", None))
            if _cache.get("key") == key:
                return _cache["view"]
            out = _original(z)                                               # [N, N, C] fp32
            if _cache_allowed(out.numel() * out.element_size(), out.device):
                channels_first = out.permute(2, 0, 1).contiguous()           # what f_forward builds next
                _cache.clear()
                _cache.update(key=key, input=z, view=channels_first.permute(1, 2, 0))
                return _cache["view"]
            return out

        norm.forward = MethodType(norm_forward, norm)
        patches.append((norm, original_norm))
        status.normalize_hooks += 1

    for module in model.modules():
        if type(module).__name__ != "DiffusionTransformer":
            continue
        blocks = tuple(getattr(module, "blocks", ()))
        if not blocks:
            continue
        compatible = all(
            hasattr(block, "attention_pair_bias")
            and hasattr(block, "conditioned_transition_block")
            and hasattr(block.attention_pair_bias, "linear_nobias_z")
            and hasattr(block.attention_pair_bias, "layernorm_z")
            for block in blocks
        )
        if not compatible:
            continue
        original = module.forward
        cache: dict[str, Any] = {}
        graphs: dict[Any, Any] = {}
        fusable = all(_token_block_fusable(block) for block in blocks)
        local_fusable = fusable and all(_local_block_fusable(block) for block in blocks) and _local_kernel_enabled()

        def forward(
            module_self: Any,
            a: Any,
            s: Any,
            z: Any,
            n_queries: int | None = None,
            n_keys: int | None = None,
            chunk_size: int | None = None,
            enable_efficient_fusion: bool = False,
            extra_attn_bias: Any = None,
            *,
            _original=original,
            _status=status,
            _cache=cache,
            _graphs=graphs,
            _epoch=epoch,
            _fusable=fusable,
            _local_fusable=local_fusable,
        ):
            if getattr(module_self, "training", True) and not _inference_forward(module_self):
                _status.fallbacks += 1
                return _original(a, s, z, n_queries=n_queries, n_keys=n_keys,
                                 chunk_size=chunk_size, enable_efficient_fusion=enable_efficient_fusion,
                                 extra_attn_bias=extra_attn_bias)
            if n_queries is not None or n_keys is not None:
                if (_local_fusable and _inference_forward(module_self) and a.dim() == 3 and s.dim() == 3 and z.dim() == 5
                        and z.shape[0] in (1, a.shape[0]) and z.shape[-3] == n_queries and z.shape[-2] == n_keys
                        and extra_attn_bias is None):
                    def local_blocks(a_in: Any, s_in: Any, p_in: Any) -> Any:
                        for block in module_self.blocks:
                            a_in = _run_block_inference_local(block, a_in, s_in, p_in, n_queries, n_keys)
                        return a_in

                    sig = tuple(_block_param_signature(block) for block in module_self.blocks)
                    a = _run_graphed(_graphs, _status, ("local", n_queries, n_keys, sig) + _graph_key(a, s, z), local_blocks, (a, s, z))
                    _status.local_calls += 1
                    return a
                _status.fallbacks += 1
                return _original(
                    a,
                    s,
                    z,
                    n_queries=n_queries,
                    n_keys=n_keys,
                    chunk_size=chunk_size,
                    enable_efficient_fusion=enable_efficient_fusion,
                    extra_attn_bias=extra_attn_bias,
                )
            if _inference_forward(module_self) and z.dim() == 3 and (extra_attn_bias is None or extra_attn_bias.dim() <= 3):
                # ---- inference: all-layer projection, reused across the denoising steps of one pair tensor
                key = None
                if (_status.conditioning_hooks and _version(z) is not None
                        and (extra_attn_bias is None or _version(extra_attn_bias) is not None)):
                    key = (
                        _epoch.epoch, _tensor_signature(z)[1:], bool(enable_efficient_fusion), _bias_dtype(z),
                        None if extra_attn_bias is None else _tensor_signature(extra_attn_bias),
                        _weights_signature(module_self),
                    )
                if key is not None and _cache.get("key") == key:
                    biases = _cache["biases"]
                    _status.bias_cache_hits += 1
                else:
                    _cache.clear()
                    _graphs.clear()
                    biases = _inference_token_biases(module_self, z, efficient=bool(enable_efficient_fusion), extra_attn_bias=extra_attn_bias)
                    _status.bias_builds += 1
                    if key is not None and _cache_allowed(biases.numel() * biases.element_size(), biases.device):
                        _cache.update(key=key, input=z, biases=biases, extra=extra_attn_bias)
                        _status.bias_cache_bytes = biases.numel() * biases.element_size()
                run = _run_block_inference if _fusable else _run_block_inference_modules

                def token_blocks(a_in: Any, s_in: Any, _biases=biases, _run=run) -> Any:
                    for index, block in enumerate(module_self.blocks):
                        a_in = _run(block, a_in, s_in, _biases[index])
                    return a_in

                if key is not None and _cache.get("key") == key:
                    a = _run_graphed(_graphs, _status, ("token", key) + _graph_key(a, s), token_blocks, (a, s))
                else:
                    _status.eager_calls += 1
                    a = token_blocks(a, s)
                _status.calls += 1
                return a
            pair = z.movedim(-3, -1) if enable_efficient_fusion else z
            all_biases = _project_all_biases(
                module_self,
                pair,
                pair_is_normalized=enable_efficient_fusion,
            )
            batch_dims = pair.ndim - 3

            def run_range(value: Any, start: int, stop: int) -> Any:
                for index in range(start, stop):
                    value = _run_block(
                        module_self.blocks[index],
                        value,
                        s,
                        _layer_bias(all_biases, index, batch_dims),
                        extra_attn_bias,
                    )
                return value

            blocks_per_ckpt = getattr(module_self, "blocks_per_ckpt", None)
            if torch.is_grad_enabled() and blocks_per_ckpt:
                for start in range(0, len(module_self.blocks), blocks_per_ckpt):
                    stop = min(start + blocks_per_ckpt, len(module_self.blocks))

                    def run(value: Any, *, _start=start, _stop=stop):
                        return run_range(value, _start, _stop)

                    a = checkpoint(run, a, use_reentrant=False)
            else:
                a = run_range(a, 0, len(module_self.blocks))
            _status.calls += 1
            return a

        module.forward = MethodType(forward, module)
        if status.release_workspace is not None:
            # Local transformers also own graph dictionaries, but do not
            # populate their token-bias cache and will never be released here.
            token_caches.append((cache, graphs))
        patches.append((module, original))
        status.installed += 1
        if fusable:
            status.merged_weights += len(blocks)
    object.__setattr__(model, "_lifernel_diffusion_pair_bias_patches_v1", patches)
    object.__setattr__(model, "_lifernel_diffusion_pair_bias_status_v1", status)
    return status


def uninstall_opendde_diffusion_pair_bias_fusion(model: Any) -> None:
    status = getattr(model, "_lifernel_diffusion_pair_bias_status_v1", None)
    if status is not None:
        status.release_workspace = None
    memo = getattr(model, "_lifernel_p1_pair_view_memo", None)
    if memo is not None:
        memo.restore()
        delattr(model, "_lifernel_p1_pair_view_memo")
    for module, original in getattr(
        model, "_lifernel_diffusion_pair_bias_patches_v1", ()
    ):
        module.forward = original
    for module in model.modules():
        if isinstance(getattr(module, "_lifernel_fused_weights", None), _TokenBlockWeights):
            delattr(module, "_lifernel_fused_weights")
    for attribute in (
        "_lifernel_diffusion_pair_bias_patches_v1",
        "_lifernel_diffusion_pair_bias_status_v1",
    ):
        if hasattr(model, attribute):
            delattr(model, attribute)
