"""Whole-module BioIR delegates for OpenDDE inference.

This module deliberately imports BioIR and PyTorch lazily.  Importing
``opendde_kernel`` therefore remains side-effect free, while an explicitly selected
BioIR inference route can replace a compatible OpenDDE module as one unit.
Unsupported calls fail closed to the caller-owned Torch implementation.
"""

from __future__ import annotations

import inspect
import json
import os
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from types import MethodType
from typing import Any

_DELEGATE_CONTRACT_FALLBACK = object()


class _LazyPairBiases:
    """A sized, repeatable sequence that retains no previously yielded bias."""
    def __init__(self, count, project):
        self.count, self.project = count, project

    def __len__(self):
        return self.count

    def __iter__(self):
        for index in range(self.count):
            yield self.project(index)

    def __getitem__(self, index):
        if not isinstance(index, int):
            raise TypeError('streamed bias indices must be integers')
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        return self.project(index)


def _stream_pair_biases_if_requested(transformer, z, payload):
    """Keep BioIR's fused affine/normalization math, project one layer at a time."""
    if (os.environ.get('LIFERNEL_CP_STREAM_DIFFUSION_BIAS', '0') != '1'
            or os.environ.get('LIFERNEL_INFERENCE_BACKEND') != 'opendde_kernel'
            or int(os.environ.get('LIFERNEL_CP_SIZE', '1')) <= 1):
        return None
    import torch
    if torch.is_grad_enabled() or z.requires_grad:
        return None
    depth, heads = len(transformer.layers), transformer._num_heads
    pair_count = z.numel() // z.shape[-1]
    estimated_bytes = pair_count * depth * heads * z.element_size()
    if estimated_bytes < 4 * 1024**3:
        return None
    from bionemo_ir._torch.layers.transformers.diffusion_transformer import (
        build_bias_mega_weight, layer_norm_transpose)
    weight = build_bias_mega_weight(transformer.layers)
    # Match BioIR's normalization and layout once per sequence, not once per
    # layer. Keep only its transposed result, never both normalization buffers.
    *batch_dims, rows, columns, channels = z.shape
    multiple = transformer._bias_pad_multiple
    padded_columns = ((columns+multiple-1)//multiple)*multiple if multiple>0 else columns
    batch = 1
    for size in batch_dims:
        batch *= size
    norm_rows = int(os.environ.get('LIFERNEL_CP_STREAM_DIFFUSION_NORM_ROWS', '0'))
    if norm_rows < 0:
        raise ValueError('stream diffusion norm rows must be nonnegative')
    if norm_rows:
        # The padded zero rows normalize to zero (affine=False). Write them
        # directly; normalize real rows with the same BioIR kernel, bounded
        # workspace, avoiding a full padded input and a full normalized copy.
        transposed = torch.empty((channels,batch*rows*padded_columns),device=z.device,dtype=z.dtype)
        destination = transposed.view(channels,batch,rows,padded_columns)
        source = z.reshape(batch,rows,columns,channels)
        for batch_index in range(batch):
            for begin in range(0,rows,norm_rows):
                end = min(rows,begin+norm_rows)
                normalized = layer_norm_transpose(source[batch_index,begin:end].reshape(-1,channels),None,None,
                    eps=transformer._norm_eps,elementwise_affine=False,layout='nd->nd',rms_norm=False)
                destination[:,batch_index,begin:end,:columns].copy_(normalized.reshape(-1,channels).t().reshape(channels,end-begin,columns))
                if padded_columns != columns:
                    destination[:,batch_index,begin:end,columns:].zero_()
                del normalized
    else:
        normalized_input = z
        if padded_columns != columns:
            import torch.nn.functional as F
            normalized_input = F.pad(z,(0,0,0,padded_columns-columns))
        normalized = layer_norm_transpose(normalized_input.reshape(-1,channels),None,None,
            eps=transformer._norm_eps,elementwise_affine=False,layout='nd->nd',rms_norm=False)
        transposed = normalized.reshape(-1,channels).t().contiguous()
        del normalized, normalized_input
    stats = getattr(transformer, '_lifernel_stream_bias_stats_v1', None)
    if stats is None:
        stats = dict(sequences=0, layer_projections=0, avoided_mega_output_bytes=0)
        object.__setattr__(transformer, '_lifernel_stream_bias_stats_v1', stats)
    stats['sequences'] += 1
    stats['avoided_mega_output_bytes'] = max(stats['avoided_mega_output_bytes'], estimated_bytes)
    def project(index):
        projected = torch.mm(weight[index*heads:(index+1)*heads],transposed)
        projected = projected.reshape(heads,batch,rows,padded_columns)
        projected = (projected.squeeze(1).unsqueeze(0) if batch==1
                     else projected.permute(1,0,2,3).contiguous())
        projected = projected.view(*batch_dims,heads,rows,padded_columns)
        stats['layer_projections'] += 1
        return projected if payload is None else _merge_structural_pair_bias([projected],payload)[0]
    if stats['sequences'] == 1:
        print('LIFERNEL_CP_STREAM_DIFFUSION_BIAS=' + json.dumps(dict(
            layers=depth, heads=heads, estimated_mega_output_bytes=estimated_bytes,
            policy='same_BioIR_shared_normalization_weight_fusion_per_layer_GEMM'),sort_keys=True),flush=True)
    return _LazyPairBiases(depth, project)


def _merge_structural_pair_bias(
    projected_biases: list[Any], structural_bias: Any
) -> list[Any]:
    """Add OpenDDE's structural pair bias to BioIR's projected biases.

    OpenDDE adds the head-independent structural bias after each layer's pair
    projection. BioIR fuses those projections into one mega-GEMM and pads the
    key dimension for its attention kernel. Adding the structural term to each
    projected result preserves OpenDDE's placement while retaining BioIR's
    high-throughput projection and attention path.
    """

    import torch.nn.functional as F

    merged = []
    for projected in projected_biases:
        extra = structural_bias.to(
            dtype=projected.dtype,
            device=projected.device,
        )
        while extra.ndim < projected.ndim - 1:
            extra = extra.unsqueeze(0)
        if extra.ndim == projected.ndim - 1:
            extra = extra.unsqueeze(-3)
        if extra.ndim != projected.ndim:
            raise ValueError(
                "structural_pair_attn_bias rank is incompatible with BioIR "
                f"projected bias: {tuple(extra.shape)} vs {tuple(projected.shape)}"
            )
        if tuple(extra.shape[-2:-1]) != tuple(projected.shape[-2:-1]):
            raise ValueError(
                "structural_pair_attn_bias query length is incompatible with "
                f"BioIR projected bias: {tuple(extra.shape)} vs "
                f"{tuple(projected.shape)}"
            )
        key_padding = int(projected.shape[-1]) - int(extra.shape[-1])
        if key_padding < 0:
            raise ValueError(
                "structural_pair_attn_bias key length exceeds BioIR projected "
                f"bias: {tuple(extra.shape)} vs {tuple(projected.shape)}"
            )
        if key_padding:
            extra = F.pad(extra, (0, key_padding))
        merged.append(projected + extra)
    return merged


def _install_structural_pair_bias_bridge(transformer: Any) -> ContextVar[Any]:
    """Extend a BioIR token transformer with OpenDDE structural pair bias."""

    existing = getattr(
        transformer,
        "_lifernel_structural_pair_bias_context_v1",
        None,
    )
    if existing is not None:
        return existing
    original = transformer._precompute_all_biases
    context: ContextVar[Any] = ContextVar(
        f"lifernel_structural_pair_bias_{id(transformer)}",
        default=None,
    )

    def precompute_with_structural_bias(_transformer, z):
        payload = context.get()
        streamed = _stream_pair_biases_if_requested(_transformer,z,payload)
        if streamed is not None:
            return streamed
        projected = original(z)
        if payload is None:
            return projected
        return _merge_structural_pair_bias(projected, payload)

    transformer._precompute_all_biases = MethodType(
        precompute_with_structural_bias,
        transformer,
    )
    object.__setattr__(
        transformer,
        "_lifernel_structural_pair_bias_context_v1",
        context,
    )
    return context


def _call_with_supported_kwargs(
    function: Any, /, *args: Any, **kwargs: Any
) -> Any:
    """Call a versioned OpenDDE method without inventing source arguments.

    OpenDDE's module contracts evolve independently of BioIR.  In particular,
    current stage3-noCP removed ``inplace_safe`` from MSA ``forward`` and
    ``z_token_dim`` from ``_prepare_msa_sample``. Only those known retired
    hints may be filtered; active model data and selectors remain untouched.
    """

    from .consumer_contract import call_source_compatible
    hints = ('z_token_dim',) if getattr(function, '__name__', '') == '_prepare_msa_sample' else ()
    return call_source_compatible(function, *args, removed_hints=hints, **kwargs)


def _call_delegate_fail_closed(
    *,
    status: BioIRModuleStatus,
    label: str,
    call: Any,
) -> Any:
    """Run one optional delegate while preserving recoverable Torch calls.

    Only interface/contract failures are recoverable.  CUDA runtime failures,
    OOMs and distributed errors intentionally propagate: retrying those on the
    Torch path can hide the real fault or leave a device in an unsafe state.
    """

    events = None
    if os.environ.get("LIFERNEL_PROFILE_BIOIR_MODULES") == "1":
        import torch

        if torch.cuda.is_available():
            events = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            events[0].record()
    try:
        value = call()
    except (
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        NotImplementedError,
        TypeError,
        ValueError,
    ) as error:
        status.fallbacks += 1
        status.last_fallback = (
            f"delegate_contract_error:{label}:{type(error).__name__}:{error}"
        )
        return _DELEGATE_CONTRACT_FALLBACK
    if events is not None:
        events[1].record()
        pairs = getattr(status, "_lifernel_cuda_event_pairs", None)
        if pairs is None:
            pairs = []
            object.__setattr__(status, "_lifernel_cuda_event_pairs", pairs)
        pairs.append(events)
    return value


def _require_tensor_shape(value: Any, expected_shape: Any, label: str) -> Any:
    """Validate an optional delegate result before it escapes its fallback gate."""

    shape = getattr(value, "shape", None)
    if shape is None:
        raise TypeError(f"{label} returned a non-tensor value")
    if tuple(shape) != tuple(expected_shape):
        raise ValueError(
            f"{label} returned shape {tuple(shape)}, expected {tuple(expected_shape)}"
        )
    return value


def _debug_module_parity(label: str, reference: Any, candidate: Any) -> None:
    """Emit a compact real-input parity report when explicitly requested."""

    if os.environ.get("LIFERNEL_DEBUG_BIOIR_MODULES") != "1":
        return
    import torch

    reference_values = reference if isinstance(reference, tuple) else (reference,)
    candidate_values = candidate if isinstance(candidate, tuple) else (candidate,)
    payload: dict[str, object] = {"module": label, "outputs": []}
    outputs = payload["outputs"]
    assert isinstance(outputs, list)
    for index, (expected, actual) in enumerate(
        zip(reference_values, candidate_values, strict=True)
    ):
        expected_finite = torch.isfinite(expected)
        actual_finite = torch.isfinite(actual)
        shared = expected_finite & actual_finite
        delta = actual.float() - expected.float()
        outputs.append(
            {
                "index": index,
                "shape": list(actual.shape),
                "reference_nonfinite": int((~expected_finite).sum().item()),
                "candidate_nonfinite": int((~actual_finite).sum().item()),
                "mse_finite": (
                    float((delta[shared] ** 2).mean().item())
                    if bool(shared.any())
                    else None
                ),
                "max_abs_finite": (
                    float(delta[shared].abs().max().item())
                    if bool(shared.any())
                    else None
                ),
                "candidate_max_abs_finite": (
                    float(actual[actual_finite].float().abs().max().item())
                    if bool(actual_finite.any())
                    else None
                ),
            }
        )
    print("LIFERNEL_BIOIR_MODULE_PARITY=" + json.dumps(payload, sort_keys=True))


def _install_first_nonfinite_hook(module: Any, label: str) -> list[Any]:
    """Report the first BioIR submodule producing a non-finite tensor."""

    if os.environ.get("LIFERNEL_DEBUG_BIOIR_MODULES") != "1":
        return []
    import torch

    state = {"reported": False}
    handles = []

    def tensors(value: Any):
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    for name, child in module.named_modules():
        if not name:
            continue

        def hook(_child, _inputs, output, *, _name=name):
            if state["reported"]:
                return
            for value in tensors(output):
                finite = torch.isfinite(value)
                if not bool(finite.all()):
                    state["reported"] = True
                    valid = value[finite]
                    payload = {
                        "module": label,
                        "site": _name,
                        "shape": list(value.shape),
                        "nonfinite": int((~finite).sum().item()),
                        "max_abs_finite": (
                            float(valid.float().abs().max().item())
                            if valid.numel()
                            else None
                        ),
                    }
                    print(
                        "LIFERNEL_BIOIR_FIRST_NONFINITE="
                        + json.dumps(payload, sort_keys=True)
                    )
                    return

        handles.append(child.register_forward_hook(hook))
    return handles


def _install_cuda_profile_hooks(
    status: Any,
    named_modules: dict[str, Any],
) -> None:
    """Attach opt-in asynchronous CUDA timers to structural submodules."""

    if os.environ.get("LIFERNEL_PROFILE_BIOIR_MODULES") != "1":
        return
    import torch

    if not torch.cuda.is_available():
        return
    event_store = getattr(status, "_lifernel_nested_cuda_events", None)
    if event_store is None:
        event_store = {}
        object.__setattr__(status, "_lifernel_nested_cuda_events", event_store)
    handles = getattr(status, "_lifernel_profile_handles", None)
    if handles is None:
        handles = []
        object.__setattr__(status, "_lifernel_profile_handles", handles)
    for name, module in named_modules.items():
        pending: list[Any] = []
        pairs: list[Any] = []
        event_store[name] = pairs

        def before(_module, _inputs, *, _pending=pending):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            _pending.append(start)

        def after(_module, _inputs, output, *, _pending=pending, _pairs=pairs):
            if _pending:
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                _pairs.append((_pending.pop(), end))
            return output

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))


def _debug_parameter_summary(module: Any, label: str) -> None:
    if os.environ.get("LIFERNEL_DEBUG_BIOIR_MODULES") != "1":
        return
    import torch

    invalid = []
    largest = []
    for name, parameter in module.named_parameters():
        finite = torch.isfinite(parameter)
        if not bool(finite.all()):
            invalid.append(
                {
                    "name": name,
                    "nonfinite": int((~finite).sum().item()),
                    "numel": parameter.numel(),
                }
            )
        elif parameter.numel():
            largest.append((float(parameter.float().abs().max().item()), name))
    payload = {
        "module": label,
        "invalid_count": len(invalid),
        "invalid": invalid[:5],
        "largest": [
            {"name": name, "max_abs": value}
            for value, name in sorted(largest, reverse=True)[:5]
        ],
    }
    print("LIFERNEL_BIOIR_PARAMETER_SUMMARY=" + json.dumps(payload, sort_keys=True))


def _strict_load_converted_weights(
    *,
    source: Any,
    delegate: Any,
    config: Any,
    converter: Any,
    label: str,
    dtype: Any | None = None,
) -> None:
    """Refresh an inference delegate from the source module's current weights."""

    import torch

    converted = converter(config, source.state_dict(), prefix="")
    incompatible = delegate.load_state_dict(converted, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"BioIR {label} strict load returned incompatible keys: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    first_parameter = next(source.parameters())
    if dtype is None:
        delegate.to(device=first_parameter.device)
    else:
        delegate.to(device=first_parameter.device, dtype=dtype)
    delegate.eval()
    invalid = [
        name
        for name, parameter in delegate.named_parameters()
        if not bool(torch.isfinite(parameter).all())
    ]
    if invalid:
        preview = ", ".join(invalid[:5])
        raise RuntimeError(
            f"BioIR {label} has {len(invalid)} non-finite parameters after "
            f"checkpoint conversion: {preview}"
        )
    _debug_parameter_summary(delegate, label)


def _refresh_delegate_after_checkpoint(
    *,
    root_model: Any,
    source: Any,
    delegate: Any,
    config: Any,
    converter: Any,
    label: str,
    status: BioIRModuleStatus,
    dtype: Any | None = None,
) -> None:
    """Resynchronise a delegate after OpenDDE loads the root checkpoint.

    OpenDDE constructs the model first and calls ``load_state_dict`` later.
    Delegates installed during construction must therefore not retain the
    source module's uninitialised parameters.
    """

    def refresh(_model: Any, _incompatible_keys: Any) -> None:
        try:
            _strict_load_converted_weights(
                source=source,
                delegate=delegate,
                config=config,
                converter=converter,
                label=label,
                dtype=dtype,
            )
        except Exception as error:
            status.active = "torch"
            status.reason = f"checkpoint_refresh_failed:{type(error).__name__}:{error}"
            raise RuntimeError(
                f"failed to refresh BioIR {label} after checkpoint load"
            ) from error
        status.active = "bioir"
        status.reason = f"{label}_delegate_checkpoint_ready"

    handle = root_model.register_load_state_dict_post_hook(refresh)
    handles = getattr(root_model, "_lifernel_bioir_checkpoint_hooks_v1", None)
    if handles is None:
        handles = []
        object.__setattr__(root_model, "_lifernel_bioir_checkpoint_hooks_v1", handles)
    handles.append(handle)


@dataclass
class BioIRModuleStatus:
    """One inspectable module-routing decision."""

    site: str
    requested: str
    active: str
    reason: str
    calls: int = 0
    fallbacks: int = 0
    last_fallback: str | None = None

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        shared_cache = getattr(self, "_lifernel_shared_diffusion_cache", None)
        if shared_cache is not None:
            payload["shared_diffusion_cache"] = dict(shared_cache)
        atom_adaln = getattr(self, "_lifernel_atom_adaln_dtype_guard", None)
        if atom_adaln is not None:
            payload["atom_adaln_mixed_dtype"] = dict(atom_adaln)
        pairs = getattr(self, "_lifernel_cuda_event_pairs", None)
        if pairs:
            import torch

            torch.cuda.synchronize()
            samples = [float(start.elapsed_time(end)) for start, end in pairs]
            payload["profile_cuda_ms"] = sum(samples)
            payload["profile_cuda_calls"] = len(samples)
        nested = getattr(self, "_lifernel_nested_cuda_events", None)
        if nested:
            import torch

            torch.cuda.synchronize()
            payload["profile_nested_cuda_ms"] = {
                name: sum(float(start.elapsed_time(end)) for start, end in events)
                for name, events in sorted(nested.items())
            }
            payload["profile_nested_cuda_calls"] = {
                name: len(events) for name, events in sorted(nested.items())
            }
        return payload


def selected_bioir_components(value: str | None = None) -> frozenset[str]:
    """Parse structural BioIR components, never N/P benchmark dispatch.

    Explicit BioIR inference is coverage-first, so the default requests every
    implemented component.  Individual delegates still fail closed at their
    real call boundary, and known unsafe components remain explicit Torch
    routes rather than being silently enabled.
    """

    raw = os.environ.get("LIFERNEL_BIOIR_COMPONENTS", "all") if value is None else value
    names = {item.strip().lower() for item in raw.split(",") if item.strip()}
    valid = {
        "attention",
        "input",
        "pairformer",
        "msa",
        "template",
        "diffusion",
        "distogram",
        "confidence",
    }
    if "all" in names:
        names = set(valid)
    unknown = names - valid
    if unknown:
        raise ValueError(
            "LIFERNEL_BIOIR_COMPONENTS contains unsupported names: "
            + ", ".join(sorted(unknown))
        )
    return frozenset(names)


def _status_store(model: Any) -> dict[str, BioIRModuleStatus]:
    store = getattr(model, "_lifernel_bioir_module_status_v1", None)
    if store is None:
        store = {}
        object.__setattr__(model, "_lifernel_bioir_module_status_v1", store)
    return store


def bioir_module_report(model: Any) -> tuple[dict[str, object], ...]:
    """Return a stable, serialisable hit/fallback report for one model."""

    store = getattr(model, "_lifernel_bioir_module_status_v1", {})
    return tuple(store[name].as_dict() for name in sorted(store))


def bioir_module_coverage(model: Any) -> dict[str, object]:
    """Summarise actual BioIR execution without confusing readiness with hits."""

    report = bioir_module_report(model)
    bioir_executed = []
    fallback_only = []
    partial_fallback = []
    mixed_routes = []
    torch_routes = []
    not_called = []
    for row in report:
        site = str(row["site"])
        active = str(row["active"])
        calls = int(row["calls"])
        fallbacks = int(row["fallbacks"])
        if active == "mixed":
            mixed_routes.append(site)
        if active == "torch":
            torch_routes.append(site)
        if calls == 0:
            not_called.append(site)
        elif fallbacks >= calls:
            fallback_only.append(site)
        else:
            if active == "bioir":
                bioir_executed.append(site)
            if fallbacks:
                partial_fallback.append(site)
    return {
        "requested_sites": len(report),
        "bioir_executed": tuple(bioir_executed),
        "fallback_only": tuple(fallback_only),
        "partial_fallback": tuple(partial_fallback),
        "mixed_routes": tuple(mixed_routes),
        "torch_routes": tuple(torch_routes),
        "not_called": tuple(not_called),
        "calls": sum(int(row["calls"]) for row in report),
        "fallbacks": sum(int(row["fallbacks"]) for row in report),
    }


def record_unavailable_components(model: Any, available: set[str]) -> None:
    """Make requested-but-unimplemented module families visible to users."""

    store = _status_store(model)
    for component in sorted(selected_bioir_components() - available):
        site = f"{component}.*"
        store.setdefault(
            site,
            BioIRModuleStatus(
                site=site,
                requested="bioir",
                active="torch",
                reason="component_not_yet_implemented",
            ),
        )


def record_missing_component(model: Any, component: str) -> None:
    """Report a requested structural component absent from this model."""

    site = f"{component}.*"
    _status_store(model).setdefault(
        site,
        BioIRModuleStatus(
            site=site,
            requested="bioir",
            active="torch",
            reason="opendde_component_not_found",
        ),
    )


def record_disabled_component(model: Any, component: str, reason: str) -> None:
    """Expose a requested component that deliberately remains on Torch."""

    site = f"{component}.*"
    _status_store(model)[site] = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason=reason,
    )


def record_foldcp_components(model: Any) -> BioIRModuleStatus | None:
    """Describe the existing 1xP route without claiming whole-module BioIR."""

    store = _status_store(model)
    requested = selected_bioir_components()
    pairformer_status = None
    if "attention" in requested or "pairformer" in requested:
        pairformer_status = BioIRModuleStatus(
            site="pairformer_stack",
            requested="bioir",
            active="mixed",
            reason="foldcp_bioir_triangle_attention_with_opendde_ring",
        )
        store["pairformer_stack"] = pairformer_status
    for component in sorted(requested - {"attention", "pairformer"}):
        site = f"{component}.*"
        store[site] = BioIRModuleStatus(
            site=site,
            requested="bioir",
            active="torch",
            reason="foldcp_component_not_yet_implemented",
        )
    return pairformer_status


def _pairformer_dimensions(stack: Any) -> dict[str, int]:
    blocks = tuple(stack.blocks)
    if not blocks:
        raise ValueError("empty PairformerStack")
    block = blocks[0]
    tri = block.tri_att_start
    mha = tri.mha
    return {
        "num_blocks": len(blocks),
        "token_s": int(block.c_s),
        "token_z": int(block.pair_transition.c_in),
        "num_heads": int(block.n_heads),
        "pairwise_head_width": int(mha.c_hidden),
        "pairwise_num_heads": int(mha.no_heads),
    }


def _pairformer_tensor_error(reference: Any, candidate: Any) -> dict[str, float]:
    """Return compact FP32 diagnostics without retaining full activations."""

    difference = candidate.float() - reference.float()
    squared = difference.square()
    return {
        "mse": float(squared.mean().item()),
        "max_abs": float(difference.abs().max().item()),
        "reference_rms": float(reference.float().square().mean().sqrt().item()),
    }


def _debug_pairformer_blocks_once(
    *,
    stack: Any,
    delegate: Any,
    s: Any,
    z: Any,
    pair_mask: Any,
    chunk_size: int | None,
    extra_attn_bias: Any,
) -> None:
    """Compare every converted BioIR block against the same Torch input.

    This is an explicitly gated research diagnostic.  Each ``local`` result
    feeds the identical Torch activation into both implementations, separating
    an individual block's numerical error from the cumulative 48-block drift.
    ``cumulative`` follows the actual BioIR recurrence.  cuEq is measured on
    the same teacher-forced input so that a large but acceptable reference
    delta is not misdiagnosed as a BioIR-only defect.
    """

    if getattr(stack, "_lifernel_bioir_block_debug_complete_v1", False):
        return
    object.__setattr__(stack, "_lifernel_bioir_block_debug_complete_v1", True)
    import torch
    from bionemo_ir._torch.attention_backend.utils import (
        precompute_pair_masks,
        precompute_single_masks,
    )

    if s.ndim != 2 or z.ndim != 3:
        print(
            "LIFERNEL_BIOIR_PAIRFORMER_BLOCK_REPORT="
            + json.dumps({"skipped": f"unsupported_input_rank:{s.ndim}/{z.ndim}"})
        )
        return
    explicit_pair_mask = (
        z.new_ones(z.shape[:-1]) if pair_mask is None else pair_mask
    )
    token_mask = (explicit_pair_mask != 0).any(dim=-2).to(dtype=s.dtype)
    batched_pair_mask = explicit_pair_mask.unsqueeze(0)
    batched_token_mask = token_mask.unsqueeze(0)
    precomputed_pair = precompute_pair_masks(
        delegate.config.triangle_attention_backend,
        batched_pair_mask,
        inf=delegate.config.mask_inf,
        dtype=delegate.config.torch_dtype,
    )
    precomputed_single = precompute_single_masks(
        delegate.config.pairwise_attention_backend,
        batched_token_mask,
        inf=delegate.config.mask_inf,
    )
    uses_cute = "CuTeDSL" in (
        delegate.config.triangle_attention_backend,
        delegate.config.pairwise_attention_backend,
    )

    reference_s = s.clone()
    reference_z = z.clone()
    cumulative_s = s.clone()
    cumulative_z = z.clone()
    report: list[dict[str, Any]] = []
    with torch.no_grad():
        for block_index, (source_block, converted_block) in enumerate(
            zip(stack.blocks, delegate.layers)
        ):
            source_s, source_z = source_block(
                reference_s,
                reference_z,
                explicit_pair_mask,
                triangle_multiplicative="torch",
                triangle_attention="torch",
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

            def converted_call(input_s, input_z, _block=converted_block):
                output_s, output_z = _block(
                    input_s.unsqueeze(0),
                    input_z.unsqueeze(0),
                    batched_token_mask,
                    batched_pair_mask,
                    None,
                    precomputed_masks=precomputed_pair,
                    precomputed_single_masks=precomputed_single,
                    buffers={} if uses_cute else None,
                )
                return output_s.squeeze(0), output_z.squeeze(0)

            local_s, local_z = converted_call(reference_s, reference_z)
            cumulative_s, cumulative_z = converted_call(
                cumulative_s,
                cumulative_z,
            )
            block_report: dict[str, Any] = {
                "block": block_index,
                "bioir_local_s": _pairformer_tensor_error(source_s, local_s),
                "bioir_local_z": _pairformer_tensor_error(source_z, local_z),
                "bioir_cumulative_s": _pairformer_tensor_error(
                    source_s, cumulative_s
                ),
                "bioir_cumulative_z": _pairformer_tensor_error(
                    source_z, cumulative_z
                ),
            }
            try:
                cueq_s, cueq_z = source_block(
                    reference_s,
                    reference_z,
                    explicit_pair_mask,
                    triangle_multiplicative="cuequivariance",
                    triangle_attention="cuequivariance",
                    chunk_size=chunk_size,
                    extra_attn_bias=extra_attn_bias,
                )
            except Exception as error:  # noqa: BLE001 - research evidence only
                block_report["cueq_error"] = f"{type(error).__name__}:{error}"
            else:
                block_report["cueq_local_s"] = _pairformer_tensor_error(
                    source_s, cueq_s
                )
                block_report["cueq_local_z"] = _pairformer_tensor_error(
                    source_z, cueq_z
                )
            report.append(block_report)
            reference_s, reference_z = source_s, source_z
    print(
        "LIFERNEL_BIOIR_PAIRFORMER_BLOCK_REPORT="
        + json.dumps(report, sort_keys=True)
    )


def install_pairformer_delegate(
    *,
    root_model: Any,
    stack: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install a full BioIR Pairformer inference delegate.

    The OpenDDE object remains the owner of the checkpoint parameters and the
    public forward signature.  BioIR receives a converted inference copy.
    Training/grad-enabled calls, non-BF16 calls and unsupported optional bias
    semantics execute the untouched original method.
    """

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status

    try:
        import torch
        from bionemo_ir._torch.attention_backend.utils import (
            auto_select_pairwise_attention_backend,
            auto_select_triangle_attention_backend,
        )
        from bionemo_ir._torch.layers.transformers.pairformer import PairformerModule
        from bionemo_ir.configs.modules import PairformerConfig
        from bionemo_ir.models.protenix.convert import convert_pairformer_stack_torch

        dims = _pairformer_dimensions(stack)
        if dims["token_s"] <= 0:
            raise ValueError(
                "pair-only PairformerStack is not supported by the full delegate"
            )
        config = PairformerConfig(
            **dims,
            no_update_s=False,
            attention_initial_norm=True,
            version="v1",
            dtype="bfloat16",
            s_path_dtype="bfloat16",
            triangle_attention_backend=auto_select_triangle_attention_backend(
                torch.bfloat16
            ),
            pairwise_attention_backend=auto_select_pairwise_attention_backend(
                torch.bfloat16
            ),
            trimul_high_precision=False,
            pair_mask_left_aligned=True,
            tri_attn_transposed_bias=False,
        )
        delegate = PairformerModule(config)
        converted = convert_pairformer_stack_torch(
            config,
            stack.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR Pairformer strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(stack.parameters())
        delegate.to(device=first_parameter.device, dtype=torch.bfloat16)
        delegate.eval()
        _debug_parameter_summary(delegate, "pairformer")
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=stack,
            delegate=delegate,
            config=config,
            converter=convert_pairformer_stack_torch,
            label="pairformer",
            status=status,
            dtype=torch.bfloat16,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = stack.forward
    # Bypass nn.Module.__setattr__: the converted copy is an execution cache,
    # not checkpoint state and must not duplicate parameters in state_dict().
    object.__setattr__(stack, "_lifernel_bioir_pairformer_delegate_v1", delegate)

    def forward(
        stack_self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        extra_attn_bias=None,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
    ):
        _status.calls += 1
        fallback = None
        if torch.is_grad_enabled():
            fallback = "grad_enabled"
        elif s is None:
            fallback = "missing_single_representation"
        elif s.dtype is not torch.bfloat16 or z.dtype is not torch.bfloat16:
            fallback = f"dtype:{s.dtype}/{z.dtype}"
        elif extra_attn_bias is not None:
            fallback = "extra_attention_bias"
        if fallback is not None:
            _status.fallbacks += 1
            _status.last_fallback = fallback
            return _call_with_supported_kwargs(
                _original,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

        if os.environ.get("LIFERNEL_DEBUG_BIOIR_PAIRFORMER_BLOCKS") == "1":
            _debug_pairformer_blocks_once(
                stack=stack_self,
                delegate=_delegate,
                s=s,
                z=z,
                pair_mask=pair_mask,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

        debug_reference = None
        if os.environ.get("LIFERNEL_DEBUG_BIOIR_MODULES") == "1":
            debug_reference = _call_with_supported_kwargs(
                _original,
                s.clone(),
                z.clone(),
                None if pair_mask is None else pair_mask.clone(),
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=False,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )

        original_pair_mask = pair_mask
        # The public P1 recycling path passes ``None`` for a fully valid pair
        # grid; BioIR represents the same contract explicitly with all ones.
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        # OpenDDE pair masks are outer-product masks.  BioIR additionally asks
        # for the corresponding token mask used by AttentionPairBias.
        token_mask = (pair_mask != 0).any(dim=-2).to(dtype=s.dtype)
        unbatched = s.ndim == 2
        handles = _install_first_nonfinite_hook(_delegate, "pairformer")
        try:

            def invoke_delegate():
                if unbatched:
                    values = _delegate(
                        s.unsqueeze(0),
                        z.unsqueeze(0),
                        token_mask.unsqueeze(0),
                        pair_mask.unsqueeze(0),
                    )
                    values = tuple(value.squeeze(0) for value in values)
                else:
                    values = _delegate(s, z, token_mask, pair_mask)
                if not isinstance(values, (tuple, list)) or len(values) != 2:
                    raise TypeError("pairformer delegate must return (s, z)")
                return (
                    _require_tensor_shape(values[0], s.shape, "pairformer.s"),
                    _require_tensor_shape(values[1], z.shape, "pairformer.z"),
                )

            result = _call_delegate_fail_closed(
                status=_status,
                label="pairformer",
                call=invoke_delegate,
            )
        finally:
            for handle in handles:
                handle.remove()
        if result is _DELEGATE_CONTRACT_FALLBACK:
            return _original(
                s,
                z,
                original_pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )
        if debug_reference is not None:
            _debug_module_parity("pairformer", debug_reference, result)
        _status.active = "bioir"
        _status.reason = "full_pairformer_delegate"
        _status.last_fallback = None
        return result

    stack.forward = MethodType(forward, stack)
    status.active = "bioir"
    status.reason = "full_pairformer_delegate_ready"
    return True, original_forward


def release_pairformer_delegate(stack: Any) -> None:
    stack.__dict__.pop("_lifernel_bioir_pairformer_delegate_v1", None)


def _msa_dimensions(module: Any) -> dict[str, int]:
    blocks = tuple(module.blocks)
    if not blocks:
        raise ValueError("empty MSAModule")
    block = blocks[0]
    pair = block.pair_stack
    tri = pair.tri_att_start.mha
    return {
        "c_m": int(module.c_m),
        "c_z": int(block.c_z),
        "c_s_inputs": int(module.c_s_inputs),
        "no_blocks": len(blocks),
        "c_hidden_opm": int(block.c_hidden),
        "c_hidden_mul": int(pair.tri_mul_out.c_hidden),
        "c_hidden_pair_att": int(tri.c_hidden),
        "no_heads_pair": int(tri.no_heads),
    }


def _convert_opendde_last_msa_update(
    weights: dict[str, Any],
    *,
    block_index: int,
    dtype: Any,
) -> dict[str, Any]:
    """Convert the final OpenDDE MSA update omitted by stock BioIR.

    Current OpenDDE uses Boltz ordering in every block, including the last:
    pair-weighted MSA update -> MSA transition -> OPM. Stock BioIR removes the
    first two modules from its final block and its converter drops the weights.
    OpenDDE-Kernel restores those fused BioIR primitives and supplies their weights.
    """

    import torch

    source = f"blocks.{block_index}.msa_stack"
    target = f"msa_stack.blocks.{block_index}"
    pwa_source = f"{source}.msa_pair_weighted_averaging"
    pwa_target = f"{target}.msa_att_row"
    transition_source = f"{source}.transition_m"
    transition_target = f"{target}.msa_transition"
    return {
        f"{pwa_target}.norm_m.weight": weights[
            f"{pwa_source}.layernorm_m.weight"
        ].to(dtype),
        f"{pwa_target}.norm_m.bias": weights[
            f"{pwa_source}.layernorm_m.bias"
        ].to(dtype),
        f"{pwa_target}.norm_z.weight": weights[
            f"{pwa_source}.layernorm_z.weight"
        ].to(dtype),
        f"{pwa_target}.norm_z.bias": weights[
            f"{pwa_source}.layernorm_z.bias"
        ].to(dtype),
        f"{pwa_target}.fused_proj_m_g.weight": torch.cat(
            [
                weights[f"{pwa_source}.linear_no_bias_mv.weight"],
                weights[f"{pwa_source}.linear_no_bias_mg.weight"],
            ],
            dim=0,
        ).to(dtype),
        f"{pwa_target}.proj_z.weight": weights[
            f"{pwa_source}.linear_no_bias_z.weight"
        ].to(dtype),
        f"{pwa_target}.proj_o.weight": weights[
            f"{pwa_source}.linear_no_bias_out.weight"
        ].to(dtype),
        f"{transition_target}.norm.weight": weights[
            f"{transition_source}.layernorm1.weight"
        ].to(dtype),
        f"{transition_target}.norm.bias": weights[
            f"{transition_source}.layernorm1.bias"
        ].to(dtype),
        f"{transition_target}.fused_fc2_fc1.weight": torch.cat(
            [
                weights[f"{transition_source}.linear_no_bias_b.weight"],
                weights[f"{transition_source}.linear_no_bias_a.weight"],
            ],
            dim=0,
        ).to(dtype),
        f"{transition_target}.fc3.weight": weights[
            f"{transition_source}.linear_no_bias.weight"
        ].to(dtype),
    }


def install_msa_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR's full MSA block stack while preserving OSS sampling."""

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.attention_backend.utils import (
            auto_select_triangle_attention_backend,
        )
        from bionemo_ir._torch.layers.pair_averaging import (
            PairWeightedAveraging,
        )
        from bionemo_ir._torch.layers.transition import Transition
        from bionemo_ir._torch.modules.protenix.trunk import ProtenixMSAModule
        from bionemo_ir._torch.utils import (
            CHUNK_REGISTRY,
            MSA_TRANSITION,
        )
        from bionemo_ir.models.protenix.config import ProtenixMSAModuleConfig
        from bionemo_ir.models.protenix.convert import convert_msa_module_torch

        config = ProtenixMSAModuleConfig(
            **_msa_dimensions(module),
            dtype="bfloat16",
            triangle_attention_backend=auto_select_triangle_attention_backend(
                torch.bfloat16
            ),
            trimul_high_precision=False,
            # OpenDDE updates MSA before computing OPM from the refreshed
            # representation; match that ordering explicitly.
            opm_first=False,
        )
        delegate = ProtenixMSAModule(config)
        blocks = delegate.msa_stack.blocks
        if len(blocks) < 2:
            raise ValueError(
                "OpenDDE final-block MSA semantics require a BioIR donor block"
            )
        last_index = len(blocks) - 1
        blocks[last_index].msa_att_row = PairWeightedAveraging(
            c_m=config.c_m,
            c_z=config.c_z,
            c_h=config.c_hidden_msa_att,
            num_heads=config.no_heads_msa,
            inf=config.mask_inf,
            eps=config.norm_epsilon,
            dtype=config.torch_dtype,
            skip_create_weights=config.skip_create_weights,
        )
        blocks[last_index].msa_transition = Transition(
            dim=config.c_m,
            hidden=config.c_m * config.transition_n,
            layer_idx=last_index,
            eps=config.norm_epsilon,
            dtype=config.torch_dtype,
            skip_create_weights=config.skip_create_weights,
            auto_chunk_policy=CHUNK_REGISTRY.get(MSA_TRANSITION),
        )

        def convert_with_last_msa_update(config, weights, *, prefix=""):
            if prefix:
                raise ValueError(
                    "OpenDDE-Kernel OpenDDE MSA conversion expects module-relative weights"
                )
            converted_weights = convert_msa_module_torch(
                config,
                weights,
                prefix=prefix,
            )
            converted_weights.update(
                _convert_opendde_last_msa_update(
                    weights,
                    block_index=last_index,
                    dtype=config.torch_dtype,
                )
            )
            return converted_weights

        converted = convert_with_last_msa_update(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR MSA strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device, dtype=torch.bfloat16)
        delegate.eval()
        _debug_parameter_summary(delegate, "msa")
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_with_last_msa_update,
            label="msa",
            status=status,
            dtype=torch.bfloat16,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    object.__setattr__(module, "_lifernel_bioir_msa_delegate_v1", delegate)

    def forward(
        module_self,
        input_feature_dict,
        z,
        s_inputs,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
    ):
        _status.calls += 1
        fallback = None
        if torch.is_grad_enabled():
            fallback = "grad_enabled"
        elif z.dtype is not torch.bfloat16:
            fallback = f"dtype:{z.dtype}"
        if fallback is not None:
            _status.fallbacks += 1
            _status.last_fallback = fallback
            return _call_with_supported_kwargs(
                _original,
                input_feature_dict,
                z,
                s_inputs,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        debug_reference = None
        if os.environ.get("LIFERNEL_DEBUG_BIOIR_MODULES") == "1":
            debug_reference = _call_with_supported_kwargs(
                _original,
                input_feature_dict,
                z.clone(),
                s_inputs.clone(),
                None if pair_mask is None else pair_mask.clone(),
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=False,
                chunk_size=chunk_size,
            )

        # Keep OpenDDE's valid-first sampling contract verbatim; only the
        # homogeneous MSA block stack is delegated.  Sampled rows are valid by
        # construction, matching the source path's implicit all-ones mask.
        msa_sample = _call_delegate_fail_closed(
            status=_status,
            label="msa_prepare",
            call=lambda: _call_with_supported_kwargs(
                module_self._prepare_msa_sample,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                z_token_dim=z.shape[-2],
            ),
        )
        if msa_sample is _DELEGATE_CONTRACT_FALLBACK:
            return _call_with_supported_kwargs(
                _original,
                input_feature_dict,
                z,
                s_inputs,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        if msa_sample is None:
            # No MSA rows means the source module is a no-op.  Keep this
            # visible in the hit report rather than counting it as BioIR work.
            _status.fallbacks += 1
            _status.last_fallback = "no_msa_data_noop"
            return z
        original_pair_mask = pair_mask
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        msa_mask = msa_sample.new_ones(msa_sample.shape[:-1])
        handles = _install_first_nonfinite_hook(_delegate.msa_stack, "msa")
        try:
            result = _call_delegate_fail_closed(
                status=_status,
                label="msa",
                call=lambda: _require_tensor_shape(
                    _delegate.msa_stack(
                        msa_sample,
                        z,
                        msa_mask,
                        pair_mask,
                    ).to(z.dtype),
                    z.shape,
                    "msa",
                ),
            )
        finally:
            for handle in handles:
                handle.remove()
        if result is _DELEGATE_CONTRACT_FALLBACK:
            return _call_with_supported_kwargs(
                _original,
                input_feature_dict,
                z,
                s_inputs,
                original_pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        if debug_reference is not None:
            _debug_module_parity("msa", debug_reference, result)
        _status.active = "bioir"
        _status.reason = "full_msa_stack_delegate"
        _status.last_fallback = None
        return result

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_msa_stack_delegate_ready"
    return True, original_forward


def release_msa_delegate(module: Any) -> None:
    module.__dict__.pop("_lifernel_bioir_msa_delegate_v1", None)


def _template_dimensions(module: Any) -> dict[str, int]:
    stack = module.pairformer_stack
    blocks = tuple(stack.blocks)
    if not blocks:
        raise ValueError("empty TemplateEmbedder pair stack")
    pair = blocks[0]
    tri = pair.tri_att_start.mha
    return {
        "c": int(module.c),
        "c_z": int(module.c_z),
        "n_blocks": len(blocks),
        "pairwise_head_width": int(tri.c_hidden),
        "pairwise_num_heads": int(tri.no_heads),
        "num_intermediate_factor": int(
            pair.pair_transition.linear_no_bias_a.weight.shape[0] // module.c
        ),
    }


def install_template_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR's public Protenix template embedder for inference."""

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.attention_backend.utils import (
            auto_select_triangle_attention_backend,
        )
        from bionemo_ir._torch.layers.triangle_nodes import (
            TriangleMultiplicationNode,
            TriangleMultiplicationNodeType,
        )
        from bionemo_ir._torch.modules.protenix.template import (
            ProtenixTemplateEmbedder,
        )
        from bionemo_ir.models.protenix.config import TemplateEmbedderConfig
        from bionemo_ir.models.protenix.convert import (
            convert_template_embedder_torch,
        )

        config = TemplateEmbedderConfig(
            **_template_dimensions(module),
            dtype="float32",
            pairformer_dtype="bfloat16",
            triangle_attention_backend=auto_select_triangle_attention_backend(
                torch.bfloat16
            ),
            trimul_high_precision=False,
        )
        delegate = ProtenixTemplateEmbedder(config)
        # BioIR's public TemplateEmbedderConfig currently assumes
        # ``hidden_dim == c`` for triangle multiplication.  OpenDDE v1.1.1
        # keeps the historical Pairformer default (128) even when the
        # template pair width is 64.  Rebuild only these two registered
        # submodules from the source module contract before strict loading;
        # all execution still uses BioIR's implementation.
        for layer_index, (source_block, delegate_layer) in enumerate(
            zip(module.pairformer_stack.blocks, delegate.pairformer_stack.layers)
        ):
            for attribute, multiplication_type in (
                ("tri_mul_out", TriangleMultiplicationNodeType.OUTGOING),
                ("tri_mul_in", TriangleMultiplicationNodeType.INCOMING),
            ):
                source_hidden = int(getattr(source_block, attribute).c_hidden)
                target = getattr(delegate_layer, attribute)
                if target.hidden_dim == source_hidden:
                    continue
                replacement = TriangleMultiplicationNode(
                    layer_idx=layer_index,
                    dim=int(module.c),
                    hidden_dim=source_hidden,
                    eps=config.norm_epsilon,
                    multiplication_type=multiplication_type,
                    dtype=delegate.pairformer_dtype,
                    skip_create_weights=config.skip_create_weights,
                    high_precision=config.trimul_high_precision,
                    pair_mask_left_aligned=True,
                )
                # BioIR's short eager path currently splits the fused
                # projection with ``dim`` rather than ``hidden_dim``.  Its
                # general transposed path uses an even split and supports the
                # OpenDDE 64->128 contract, so select that existing path for
                # this delegate instead of patching vendor code.
                replacement._forward_impl_v2_threshold = 0
                setattr(delegate_layer, attribute, replacement)
        converted = convert_template_embedder_torch(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR Template strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device, dtype=torch.bfloat16)
        delegate.eval()
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_template_embedder_torch,
            label="template",
            status=status,
            dtype=torch.bfloat16,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    object.__setattr__(module, "_lifernel_bioir_template_delegate_v1", delegate)

    def forward(
        module_self,
        input_feature_dict,
        z,
        pair_mask=None,
        triangle_attention="torch",
        triangle_multiplicative="torch",
        inplace_safe=False,
        chunk_size=None,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
    ):
        _status.calls += 1
        fallback = None
        if torch.is_grad_enabled():
            fallback = "grad_enabled"
        elif z.dtype not in {torch.float32, torch.bfloat16}:
            fallback = f"dtype:{z.dtype}"
        if fallback is not None:
            _status.fallbacks += 1
            _status.last_fallback = fallback
            return _original(
                input_feature_dict,
                z,
                pair_mask=pair_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        if "template_aatype" not in input_feature_dict or module_self.n_blocks < 1:
            _status.fallbacks += 1
            _status.last_fallback = "no_template_data"
            return _original(
                input_feature_dict,
                z,
                pair_mask=pair_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        unbatched = z.ndim == 3
        if unbatched:
            features = {
                name: value.unsqueeze(0) if torch.is_tensor(value) else value
                for name, value in input_feature_dict.items()
            }
            z_call = z.unsqueeze(0)
            mask_call = None if pair_mask is None else pair_mask.unsqueeze(0)
        else:
            features = input_feature_dict
            z_call = z
            mask_call = pair_mask

        def invoke_delegate():
            value = _delegate(features, z_call, mask_call)
            if unbatched:
                value = value.squeeze(0)
            return _require_tensor_shape(value.to(z.dtype), z.shape, "template")

        result = _call_delegate_fail_closed(
            status=_status,
            label="template",
            call=invoke_delegate,
        )
        if result is _DELEGATE_CONTRACT_FALLBACK:
            return _original(
                input_feature_dict,
                z,
                pair_mask=pair_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        _status.active = "bioir"
        _status.reason = "full_template_delegate"
        _status.last_fallback = None
        return result

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_template_delegate_ready"
    return True, original_forward


def release_template_delegate(module: Any) -> None:
    module.__dict__.pop("_lifernel_bioir_template_delegate_v1", None)


def _confidence_config(module: Any) -> Any:
    """Build BioIR's public Protenix confidence configuration from OpenDDE."""

    import torch
    from bionemo_ir._torch.attention_backend.utils import (
        auto_select_pairwise_attention_backend,
        auto_select_triangle_attention_backend,
    )
    from bionemo_ir.configs.modules import PairformerConfig
    from bionemo_ir.models.protenix.config import ConfidenceHeadConfig

    pairformer_dims = _pairformer_dimensions(module.pairformer_stack)
    pairformer_config = PairformerConfig(
        **pairformer_dims,
        no_update_s=False,
        attention_initial_norm=True,
        version="v1",
        dtype="bfloat16",
        s_path_dtype="bfloat16",
        triangle_attention_backend=auto_select_triangle_attention_backend(
            torch.bfloat16
        ),
        pairwise_attention_backend=auto_select_pairwise_attention_backend(
            torch.bfloat16
        ),
        trimul_high_precision=False,
        pair_mask_left_aligned=True,
        tri_attn_transposed_bias=False,
    )
    lower_bins = module.lower_bins.detach().float().cpu()
    if lower_bins.numel() < 2:
        raise ValueError("confidence head needs at least two distance bins")
    bin_step = float((lower_bins[1] - lower_bins[0]).item())
    return ConfidenceHeadConfig(
        c_s=int(module.c_s),
        c_z=int(module.c_z),
        c_s_inputs=int(module.c_s_inputs),
        b_pae=int(module.b_pae),
        b_pde=int(module.b_pde),
        b_plddt=int(module.b_plddt),
        b_resolved=int(module.b_resolved),
        max_atoms_per_token=int(module.max_atoms_per_token),
        distance_bin_start=float(lower_bins[0].item()),
        distance_bin_end=float(lower_bins[-1].item() + bin_step),
        distance_bin_step=bin_step,
        pairformer_config=pairformer_config,
        dtype="float32",
    )


def install_confidence_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR's confidence head for single-GPU inference.

    OpenDDE's tuple output and selective-head contract remain public. FoldCP,
    autograd and structural pair-bias calls fail closed to the original method.
    """

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.modules.protenix.confidence import (
            ProtenixConfidenceHead,
        )
        from bionemo_ir.models.protenix.convert import (
            convert_confidence_head_torch,
        )

        config = _confidence_config(module)
        delegate = ProtenixConfidenceHead(config)
        converted = convert_confidence_head_torch(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR Confidence strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device)
        delegate.eval()
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_confidence_head_torch,
            label="confidence",
            status=status,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    original_signature = inspect.signature(original_forward)
    object.__setattr__(module, "_lifernel_bioir_confidence_delegate_v1", delegate)

    def forward(
        module_self,
        *forward_args,
        _original=original_forward,
        _signature=original_signature,
        _delegate=delegate,
        _status=status,
        **forward_kwargs,
    ):
        # Preserve the consumer-owned call contract, including stage3's
        # use_embedding and older FoldCP's z_trunk_spec/inplace_safe.
        bound = _signature.bind(*forward_args, **forward_kwargs)
        bound.apply_defaults()
        call = bound.arguments
        input_feature_dict = call["input_feature_dict"]
        s_inputs = call["s_inputs"]
        s_trunk = call["s_trunk"]
        z_trunk = call["z_trunk"]
        pair_mask = call["pair_mask"]
        x_pred_coords = call["x_pred_coords"]
        use_embedding = call.get("use_embedding", True)
        z_trunk_spec = call.get("z_trunk_spec")
        compute_plddt = call.get("compute_plddt", True)
        compute_pae = call.get("compute_pae", True)
        compute_pde = call.get("compute_pde", True)
        compute_resolved = call.get("compute_resolved", True)
        _status.calls += 1
        fallback = None
        if torch.is_grad_enabled():
            fallback = "grad_enabled"
        elif not use_embedding:
            fallback = "embedding_disabled"
        elif z_trunk_spec is not None:
            fallback = "foldcp_pair_shard"
        elif input_feature_dict.get("structural_pair_attn_bias") is not None:
            fallback = "structural_pair_attention_bias"
        elif z_trunk.dtype not in {torch.float32, torch.bfloat16}:
            fallback = f"dtype:{z_trunk.dtype}"
        if fallback is not None:
            _status.fallbacks += 1
            _status.last_fallback = fallback
            return _original(*forward_args, **forward_kwargs)
        # OpenDDE's public P=1 inference path uses None to mean an entirely
        # valid token grid. BioIR needs an explicit pair mask and single mask.
        if pair_mask is None:
            pair_mask = z_trunk.new_ones(z_trunk.shape[:-1])

        unbatched = z_trunk.ndim == 3
        features = dict(input_feature_dict)
        rep_mask = _call_delegate_fail_closed(
            status=_status,
            label="confidence_prepare",
            call=lambda: module_self._select_distogram_rep_atom_mask(
                input_feature_dict,
                n_token=s_trunk.shape[-2],
            ),
        )
        if rep_mask is _DELEGATE_CONTRACT_FALLBACK:
            return _original(*forward_args, **forward_kwargs)
        features["distogram_rep_atom_mask"] = rep_mask
        if unbatched:
            features = {
                name: value.unsqueeze(0) if torch.is_tensor(value) else value
                for name, value in features.items()
            }
            s_inputs = s_inputs.unsqueeze(0)
            s_trunk = s_trunk.unsqueeze(0)
            z_trunk = z_trunk.unsqueeze(0)
            pair_mask = pair_mask.unsqueeze(0)
            x_pred_coords = x_pred_coords.unsqueeze(0)
        single_mask = (pair_mask != 0).any(dim=-2).to(dtype=s_trunk.dtype)

        def invoke_delegate():
            result = _delegate(
                features,
                s_inputs,
                s_trunk,
                z_trunk,
                x_pred_coords,
                pair_mask=pair_mask,
                single_mask=single_mask,
            )
            outputs = (
                result["plddt_logits"] if compute_plddt else None,
                result["pae_logits"] if compute_pae else None,
                result["pde_logits"] if compute_pde else None,
                result["resolved_logits"] if compute_resolved else None,
            )
            if unbatched:
                outputs = tuple(
                    None if value is None else value.squeeze(0) for value in outputs
                )
            for name, value in zip(
                ("plddt", "pae", "pde", "resolved"),
                outputs,
                strict=True,
            ):
                if value is not None and getattr(value, "shape", None) is None:
                    raise TypeError(f"confidence.{name} returned a non-tensor value")
            return outputs

        outputs = _call_delegate_fail_closed(
            status=_status,
            label="confidence",
            call=invoke_delegate,
        )
        if outputs is _DELEGATE_CONTRACT_FALLBACK:
            return _original(*forward_args, **forward_kwargs)
        _status.active = "bioir"
        _status.reason = "full_confidence_delegate"
        _status.last_fallback = None
        return outputs

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_confidence_delegate_ready"
    return True, original_forward


def release_confidence_delegate(module: Any) -> None:
    module.__dict__.pop("_lifernel_bioir_confidence_delegate_v1", None)


def _batch_feature_tree(value: Any) -> Any:
    """Add one leading model batch dimension to an OpenDDE feature tree."""

    import torch

    if torch.is_tensor(value):
        return value.unsqueeze(0)
    if isinstance(value, dict):
        return {name: _batch_feature_tree(item) for name, item in value.items()}
    return value


def install_input_embedder_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR's complete Protenix input-feature embedder."""

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.modules.protenix.embedders import (
            ProtenixInputFeatureEmbedder,
        )
        from bionemo_ir.models.protenix.config import InputFeatureEmbedderConfig
        from bionemo_ir.models.protenix.convert import (
            convert_hf_input_embedder_torch,
        )

        encoder = module.atom_attention_encoder
        transformer = encoder.atom_transformer.diffusion_transformer
        config = InputFeatureEmbedderConfig(
            c_token=int(module.c_token),
            c_atom=int(module.c_atom),
            c_atompair=int(module.c_atompair),
            c_s_inputs=int(module.c_token + sum(module.input_feature.values())),
            n_queries=int(encoder.n_queries),
            n_keys=int(encoder.n_keys),
            has_coords=False,
            esm_enabled=False,
            atom_transformer_config=_diffusion_transformer_config(
                transformer,
                local=True,
                backend="SDPA",
            ),
            dtype="float32",
        )
        delegate = ProtenixInputFeatureEmbedder(config)
        converted = convert_hf_input_embedder_torch(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR input embedder strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device)
        delegate.eval()
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_hf_input_embedder_torch,
            label="input_embedder",
            status=status,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    object.__setattr__(module, "_lifernel_bioir_input_delegate_v1", delegate)
    metadata_cache: dict[tuple[str, int], Any] = {}
    object.__setattr__(
        module,
        "_lifernel_bioir_input_metadata_v1",
        metadata_cache,
    )

    def forward(
        module_self,
        input_feature_dict,
        inplace_safe=False,
        chunk_size=None,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
        _metadata_cache=metadata_cache,
    ):
        del module_self
        _status.calls += 1
        if torch.is_grad_enabled():
            _status.fallbacks += 1
            _status.last_fallback = "grad_enabled"
            return _original(
                input_feature_dict,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        restype = input_feature_dict.get("restype")
        if restype is None:
            _status.fallbacks += 1
            _status.last_fallback = "missing_restype"
            return _original(
                input_feature_dict,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        unbatched = restype.ndim == 2
        features = (
            _batch_feature_tree(input_feature_dict) if unbatched else input_feature_dict
        )
        d_lm = features["d_lm"]
        k_windows = int(d_lm.shape[-4])
        key = (str(d_lm.device), k_windows)
        attn_metadata = _metadata_cache.get(key)
        if attn_metadata is None:
            encoder = _delegate.atom_attention_encoder
            attn_metadata = encoder.atom_transformer.build_attn_metadata(
                k_windows,
                encoder.n_queries,
                encoder.n_keys,
                d_lm.device,
            )
            _metadata_cache[key] = attn_metadata

        def invoke_delegate():
            value = _delegate(features, attn_metadata=attn_metadata)
            if unbatched:
                value = value.squeeze(0)
            if getattr(value, "shape", None) is None:
                raise TypeError("input embedder returned a non-tensor value")
            return value

        result = _call_delegate_fail_closed(
            status=_status,
            label="input",
            call=invoke_delegate,
        )
        if result is _DELEGATE_CONTRACT_FALLBACK:
            return _original(
                input_feature_dict,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        _status.active = "bioir"
        _status.reason = "full_input_embedder_delegate"
        _status.last_fallback = None
        return result

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_input_embedder_delegate_ready"
    return True, original_forward


def release_input_embedder_delegate(module: Any) -> None:
    module.__dict__.pop("_lifernel_bioir_input_delegate_v1", None)
    module.__dict__.pop("_lifernel_bioir_input_metadata_v1", None)


def install_distogram_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR's complete fp32 Protenix distogram head."""

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.modules.protenix.heads import ProtenixDistogramHead
        from bionemo_ir.models.protenix.config import DistogramHeadConfig
        from bionemo_ir.models.protenix.convert import convert_distogram_head_torch

        config = DistogramHeadConfig(
            c_z=int(module.c_z),
            no_bins=int(module.no_bins),
            dtype="float32",
        )
        delegate = ProtenixDistogramHead(
            c_z=config.c_z,
            no_bins=config.no_bins,
            dtype=config.torch_dtype,
        )
        converted = convert_distogram_head_torch(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR distogram strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device)
        delegate.eval()
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_distogram_head_torch,
            label="distogram",
            status=status,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    object.__setattr__(module, "_lifernel_bioir_distogram_delegate_v1", delegate)

    def forward(
        module_self,
        z,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
    ):
        del module_self
        _status.calls += 1
        if torch.is_grad_enabled():
            _status.fallbacks += 1
            _status.last_fallback = "grad_enabled"
            return _original(z)
        result = _call_delegate_fail_closed(
            status=_status,
            label="distogram",
            call=lambda: _require_tensor_shape(
                _delegate(z),
                (*z.shape[:-1], int(module.no_bins)),
                "distogram",
            ),
        )
        if result is _DELEGATE_CONTRACT_FALLBACK:
            return _original(z)
        _status.active = "bioir"
        _status.reason = "full_distogram_delegate"
        _status.last_fallback = None
        return result

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_distogram_delegate_ready"
    return True, original_forward


def release_distogram_delegate(module: Any) -> None:
    module.__dict__.pop("_lifernel_bioir_distogram_delegate_v1", None)


def _normalize_opendde_cached_p_lm(p_lm: Any, c_l: Any) -> Any:
    """Map OpenDDE's optional cached S=1 axis to BioIR's base cache layout."""

    if p_lm.ndim != c_l.ndim + 3:
        return p_lm
    if p_lm.shape[-5] != 1:
        raise ValueError("non_singleton_cached_sample_axis")
    return p_lm.squeeze(dim=-5)


def _diffusion_transformer_config(
    module: Any,
    *,
    local: bool,
    backend: str,
) -> Any:
    from bionemo_ir.configs.modules import DiffusionTransformerConfig

    return DiffusionTransformerConfig(
        num_blocks=int(module.n_blocks),
        num_heads=int(module.n_heads),
        dim=int(module.c_a),
        dim_single_cond=int(module.c_s),
        dim_pairwise=int(module.c_z),
        bias_proj=True,
        pair_norm=True,
        post_layer_norm=False if local else None,
        initial_norm=not local,
        attention_initial_norm=False,
        use_ada_layer_norm=True,
        use_separate_layer_norm=local,
        chain_kv_norm=local,
        attn_output_gate=True,
        conditioned_transition_using_silu=True,
        transition_expansion_factor=2,
        precompute_bias=True,
        pairwise_attention_backend=backend,
        version="v2",
        dtype="float32" if local else "bfloat16",
    )


def _diffusion_config(module: Any) -> Any:
    """Build BioIR for OpenDDE's cached diffusion-pair representation.

    OpenDDE may project a wider trunk pair channel into
    ``c_z_pair_diffusion`` while preparing its rollout cache.  The delegated
    cached path consumes that already-projected ``pair_z`` and BioIR's
    ``f_forward`` does not read ``z_trunk``.  The delegate therefore follows
    the cache width rather than requiring the trunk and diffusion widths to
    match.
    """

    import torch
    from bionemo_ir._torch.attention_backend.utils import (
        auto_select_pairwise_attention_backend,
    )
    from bionemo_ir.models.protenix.config import (
        AtomAttentionDecoderConfig,
        DiffusionAtomAttentionEncoderConfig,
        DiffusionConditioningConfig,
        DiffusionModuleConfig,
        RelativePositionEncodingConfig,
    )

    encoder = module.atom_attention_encoder
    decoder = module.atom_attention_decoder
    token_transformer = module.diffusion_transformer
    local_encoder = encoder.atom_transformer.diffusion_transformer
    local_decoder = decoder.atom_transformer.diffusion_transformer
    pair_backend = auto_select_pairwise_attention_backend(torch.bfloat16)
    encoder_transformer_config = _diffusion_transformer_config(
        local_encoder,
        local=True,
        backend="SDPA",
    )
    decoder_transformer_config = _diffusion_transformer_config(
        local_decoder,
        local=True,
        backend="SDPA",
    )
    token_transformer_config = _diffusion_transformer_config(
        token_transformer,
        local=False,
        backend=pair_backend,
    )
    conditioning = module.diffusion_conditioning
    relpe = conditioning.relpe
    conditioning_config = DiffusionConditioningConfig(
        c_s=int(module.c_s),
        c_z=int(module.c_z_pair_diffusion),
        c_s_inputs=int(module.c_s_inputs),
        c_noise_embedding=int(conditioning.fourier_embedding.c),
        sigma_data=float(module.sigma_data),
        relpe_config=RelativePositionEncodingConfig(
            r_max=int(relpe.r_max),
            s_max=int(relpe.s_max),
            c_z=int(module.c_z_pair_diffusion),
            fix_sym_check=True,
            cyclic_pos_enc=False,
        ),
        z_pair_dtype="bfloat16",
        dtype="float32",
    )
    atom_encoder_config = DiffusionAtomAttentionEncoderConfig(
        c_token=int(module.c_token),
        c_atom=int(module.c_atom),
        c_atompair=int(module.c_atompair),
        c_s=int(module.c_s),
        c_z=int(module.c_z_pair_diffusion),
        n_queries=int(encoder.n_queries),
        n_keys=int(encoder.n_keys),
        has_coords=True,
        atom_transformer_config=encoder_transformer_config,
        dtype="float32",
    )
    atom_decoder_config = AtomAttentionDecoderConfig(
        c_token=int(module.c_token),
        c_atom=int(module.c_atom),
        c_atompair=int(module.c_atompair),
        n_queries=int(decoder.n_queries),
        n_keys=int(decoder.n_keys),
        atom_transformer_config=decoder_transformer_config,
        dtype="float32",
    )
    return DiffusionModuleConfig(
        c_s=int(module.c_s),
        c_z=int(module.c_z_pair_diffusion),
        c_token=int(module.c_token),
        n_queries=int(encoder.n_queries),
        n_keys=int(encoder.n_keys),
        sigma_data=float(module.sigma_data),
        diffusion_conditioning_config=conditioning_config,
        atom_encoder_config=atom_encoder_config,
        token_transformer_config=token_transformer_config,
        atom_decoder_config=atom_decoder_config,
        dtype="float32",
    )


def _diffusion_cache_signature(tensor):
    """Storage/mutation identity for a one-rollout cache, or None if unsafe."""
    if tensor is None:
        return None
    try:
        version = int(tensor._version)
    except RuntimeError as error:
        if "Inference tensors do not track version counter" not in str(error):
            raise
        return None
    # Normalization creates fresh view objects of the same rollout storage on
    # every step. Object id is not content identity. The one-slot strong input
    # references below prevent allocator reuse while this key is live.
    return (tensor.data_ptr(), version, tuple(tensor.shape),
            tuple(tensor.stride()), tensor.storage_offset(), tensor.dtype, str(tensor.device))


def _prepare_bioir_diffusion_shared_cache(delegate, cache, features, s_inputs, s_trunk,
                                         structural_bias_context, *, token_pair_biases=None):
    """Use BioIR's official shared preparations without re-adding pair context.

    OpenDDE already conditioned pair_z and the atom-pair cache. Calling the
    complete BioIR prepare_cache would condition them twice. Prepare only the
    remaining step-invariant fields, exactly as BioIR0.2.1 does internally.
    """
    encoder = delegate.atom_attention_encoder
    decoder = delegate.atom_attention_decoder
    atom_c_l, atom_p_lm = cache["atom_c_l"], cache["atom_p_lm"]
    metadata = cache["attn_metadata"]
    n_atom, n_blocks = atom_c_l.shape[-2], atom_p_lm.shape[1]
    cache.update(
        single_s=delegate.diffusion_conditioning.prepare_single(s_inputs, s_trunk),
        atom_encoder_pair_biases=encoder.prepare_pair_biases(atom_p_lm, n_atom, metadata),
        atom_decoder_pair_biases=decoder.prepare_pair_biases(atom_p_lm, n_atom, metadata),
        atom_reduction=encoder.prepare_reduction(features["atom_to_token_idx"], cache["n_token"]),
        atom_encoder_conditioning=encoder.prepare_conditioning(atom_c_l, n_blocks, metadata),
        atom_decoder_conditioning=decoder.prepare_conditioning(atom_c_l, n_blocks, metadata),
    )
    transformer = delegate.diffusion_transformer
    prepare_pair_biases = getattr(transformer, "prepare_pair_biases", None)
    conditioning_weights = getattr(transformer, "conditioning_weights", None)
    if token_pair_biases is not None:
        # A CP-owned bias provider has already normalized its local rows. Do
        # not build a full replicated bias/cache merely to discard it below.
        cache['token_pair_biases'] = token_pair_biases
    elif callable(prepare_pair_biases):
        token = structural_bias_context.set(features.get("structural_pair_attn_bias"))
        try:
            cache["token_pair_biases"] = prepare_pair_biases(cache["pair_z"])
        finally:
            structural_bias_context.reset(token)
    if callable(conditioning_weights):
        weights = conditioning_weights()
        if weights is not None:
            cache["token_conditioning_weights"] = weights
    return cache


def install_diffusion_delegate(
    *,
    root_model: Any,
    module: Any,
    site: str,
) -> tuple[bool, Any | None]:
    """Install BioIR diffusion while reusing OpenDDE's rollout caches."""

    store = _status_store(root_model)
    status = BioIRModuleStatus(
        site=site,
        requested="bioir",
        active="torch",
        reason="delegate_build_pending",
    )
    store[site] = status
    try:
        import torch
        from bionemo_ir._torch.layers.sequence_local_atom import to_blocks
        from bionemo_ir._torch.modules.protenix.atom_attention import (
            _broadcast_token_to_atom,
        )
        from bionemo_ir._torch.modules.protenix.diffusion import (
            ProtenixDiffusionModule,
        )
        from bionemo_ir.models.protenix.convert import convert_diffusion_module_torch

        config = _diffusion_config(module)
        delegate = ProtenixDiffusionModule(config)
        converted = convert_diffusion_module_torch(
            config,
            module.state_dict(),
            prefix="",
        )
        incompatible = delegate.load_state_dict(converted, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "BioIR Diffusion strict load returned incompatible keys: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        first_parameter = next(module.parameters())
        delegate.to(device=first_parameter.device)
        delegate.eval()
        _refresh_delegate_after_checkpoint(
            root_model=root_model,
            source=module,
            delegate=delegate,
            config=config,
            converter=convert_diffusion_module_torch,
            label="diffusion",
            status=status,
        )
    except Exception as error:  # noqa: BLE001 - optional backend must fail closed
        status.reason = f"delegate_build_failed:{type(error).__name__}:{error}"
        return False, None

    original_forward = module.forward
    object.__setattr__(module, "_lifernel_bioir_diffusion_delegate_v1", delegate)
    structural_bias_context = _install_structural_pair_bias_bridge(
        delegate.diffusion_transformer
    )
    if os.environ.get("LIFERNEL_PROFILE_BIOIR_MODULES") == "1":
        token_layers = {
            f"token_layer_{index:02d}": layer
            for index, layer in enumerate(delegate.diffusion_transformer.layers)
        }
        token_attention = {
            f"token_attention_{index:02d}": layer.pair_bias_attn
            for index, layer in enumerate(delegate.diffusion_transformer.layers)
        }
        token_transition = {
            f"token_transition_{index:02d}": layer.transition
            for index, layer in enumerate(delegate.diffusion_transformer.layers)
        }
        _install_cuda_profile_hooks(
            status,
            {
                "atom_encoder_transformer": (
                    delegate.atom_attention_encoder.atom_transformer
                ),
                "token_transformer": delegate.diffusion_transformer,
                "atom_decoder_transformer": (
                    delegate.atom_attention_decoder.atom_transformer
                ),
                **token_layers,
                **token_attention,
                **token_transition,
            },
        )
    object.__setattr__(
        module,
        "_lifernel_bioir_diffusion_structural_bias_context_v1",
        structural_bias_context,
    )
    metadata_cache: dict[tuple[str, int], Any] = {}
    object.__setattr__(
        module,
        "_lifernel_bioir_diffusion_metadata_v1",
        metadata_cache,
    )
    prepared_atom_cache: dict[str, Any] = {"key": None, "value": None}
    # The extended preparation API is qualified only for BioIR 0.2.1 in
    # the explicit converged benchmark/runner scope. Keep legacy callers.
    from importlib.metadata import version
    from opendde_kernel.integrations.converged_runner import current_plan

    plan = current_plan()
    shared_cache = plan is not None and plan.backend == "bioir" and version("bionemo-ir") == "0.2.1"
    # The homogeneous packed AdaLN CUBIN has the same dtype contract in both
    # cache APIs. CP's legacy-cache delegate must not bypass this protection.
    if version("bionemo-ir") == "0.2.1":
        from opendde_kernel.integrations.bioir_adaln_contract import (
            atom_adaln_dtype_guard_enabled,
            install_atom_adaln_dtype_guard,
        )

        if atom_adaln_dtype_guard_enabled():
            status._lifernel_atom_adaln_dtype_guard = install_atom_adaln_dtype_guard(delegate)
    shared_cache_stats = {"builds": 0, "hits": 0}
    if shared_cache:
        object.__setattr__(status, "_lifernel_shared_diffusion_cache", shared_cache_stats)
    ordered_atom_flag=os.environ.get('LIFERNEL_CP_BIOIR_ORDERED_ATOM_MEAN','0')
    if ordered_atom_flag not in ('0','1'):
        raise ValueError('LIFERNEL_CP_BIOIR_ORDERED_ATOM_MEAN must be0 or1')
    if ordered_atom_flag=='1':
        if version('bionemo-ir')!='0.2.1' or int(os.environ.get('LIFERNEL_CP_SIZE','1'))<2:
            raise ValueError('ordered CP atom mean requires the pinned BioIR0.2.1 CP delegate')
        from opendde_kernel.integrations.cp_bioir_ordered_mean import install as install_ordered_cp_mean
        object.__setattr__(status,'_lifernel_cp_ordered_atom_mean',install_ordered_cp_mean(delegate.atom_attention_encoder))
    object.__setattr__(
        module,
        "_lifernel_bioir_diffusion_atom_cache_v1",
        prepared_atom_cache,
    )
    from opendde_kernel.integrations.bioir_rollout_cache_lifetime import (
        install_rollout_cache_lifetime,
    )

    install_rollout_cache_lifetime(root_model, module)

    def forward(
        module_self,
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        pair_z,
        p_lm,
        c_l,
        inplace_safe=False,
        chunk_size=None,
        use_conditioning=True,
        enable_efficient_fusion=False,
        pair_z_spec=None,
        atom_window_spec=None,
        foldcp_attention_bias=None,
        _original=original_forward,
        _delegate=delegate,
        _status=status,
        _metadata_cache=metadata_cache,
        _prepared_atom_cache=prepared_atom_cache,
        _to_blocks=to_blocks,
        _broadcast_token_to_atom=_broadcast_token_to_atom,
        _shared_cache_stats=shared_cache_stats,
    ):
        _status.calls += 1
        fallback = None
        from opendde_kernel.execution_mode import explicit_training_enabled

        if torch.is_grad_enabled() or explicit_training_enabled():
            fallback = "grad_enabled"
        elif pair_z_spec is not None or atom_window_spec is not None:
            fallback = "foldcp_shard"
        elif foldcp_attention_bias is not None:
            fallback = "foldcp_attention_bias"
        elif not use_conditioning:
            fallback = "conditioning_dropout"
        elif pair_z is None or p_lm is None or c_l is None:
            fallback = "missing_rollout_cache"
        if fallback is not None:
            _status.fallbacks += 1
            _status.last_fallback = fallback
            return _call_with_supported_kwargs(
                _original,
                x_noisy,
                t_hat_noise_level,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                pair_z,
                p_lm,
                c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
                pair_z_spec=pair_z_spec,
                atom_window_spec=atom_window_spec,
                foldcp_attention_bias=foldcp_attention_bias,
            )

        original_delegate_inputs = (
            x_noisy,
            t_hat_noise_level,
            input_feature_dict,
            s_inputs,
            s_trunk,
            z_trunk,
            pair_z,
            p_lm,
            c_l,
        )
        if "atom_to_token_idx" not in input_feature_dict:
            _status.fallbacks += 1
            _status.last_fallback = "missing_atom_to_token_idx"
            return _call_with_supported_kwargs(
                _original,
                *original_delegate_inputs,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
                pair_z_spec=pair_z_spec,
                atom_window_spec=atom_window_spec,
                foldcp_attention_bias=foldcp_attention_bias,
            )

        # ``AtomAttentionEncoder.prepare_cache(..., r_l=True)`` keeps an
        # explicit singleton sample axis in OpenDDE's cached p_lm.  BioIR's
        # cached contract is sample-independent and expands over S inside
        # ``run_coords_cached``.  Remove exactly that singleton axis at the
        # boundary; a raw sample-independent cache is already in the target
        # layout and is left unchanged.
        try:
            p_lm = _normalize_opendde_cached_p_lm(p_lm, c_l)
        except ValueError as error:
            _status.fallbacks += 1
            _status.last_fallback = str(error)
            return _call_with_supported_kwargs(
                _original,
                x_noisy,
                t_hat_noise_level,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                pair_z,
                p_lm,
                c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
                pair_z_spec=pair_z_spec,
                atom_window_spec=atom_window_spec,
                foldcp_attention_bias=foldcp_attention_bias,
            )

        cache_inputs, structural_bias = (), None
        if shared_cache:
            cache_inputs = (p_lm, c_l, s_inputs, s_trunk, pair_z,
                            input_feature_dict["atom_to_token_idx"])
            structural_bias = input_feature_dict.get("structural_pair_attn_bias")
            signatures = tuple(_diffusion_cache_signature(t) for t in cache_inputs)
            parameter_signatures = tuple(_diffusion_cache_signature(p) for p in _delegate.parameters())
            structural_signature = _diffusion_cache_signature(structural_bias)
            cacheable = (all(s is not None for s in signatures + parameter_signatures)
                         and (structural_bias is None or structural_signature is not None))
            atom_cache_key = (signatures, parameter_signatures, structural_signature,
                              torch.is_autocast_enabled("cuda"),
                              torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
                              bool(torch.backends.cuda.matmul.allow_tf32))
        else:
            cacheable = True
            atom_cache_key = tuple(value for tensor in (p_lm, c_l, s_trunk)
                                   for value in (int(tensor.data_ptr()), int(getattr(tensor, "_version", 0))))
        unbatched = x_noisy.ndim == 3
        if unbatched:
            x_noisy = x_noisy.unsqueeze(0)
            t_hat_noise_level = t_hat_noise_level.unsqueeze(0)
            s_inputs = s_inputs.unsqueeze(0)
            s_trunk = s_trunk.unsqueeze(0)
            if z_trunk is not None:
                z_trunk = z_trunk.unsqueeze(0)
            pair_z = pair_z.unsqueeze(0)
            p_lm = p_lm.unsqueeze(0)
            c_l = c_l.unsqueeze(0)
            atom_to_token_idx = input_feature_dict["atom_to_token_idx"].unsqueeze(0)
        else:
            atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
        key = (str(p_lm.device), int(p_lm.shape[1]))
        attn_metadata = _metadata_cache.get(key)
        if attn_metadata is None:
            attn_metadata = (
                _delegate.atom_attention_encoder.atom_transformer.build_attn_metadata(
                    int(p_lm.shape[1]),
                    _delegate.n_queries,
                    _delegate.n_keys,
                    p_lm.device,
                )
            )
            if shared_cache and len(_metadata_cache) >= 8:
                _metadata_cache.pop(next(iter(_metadata_cache)))
            _metadata_cache[key] = attn_metadata
        features = dict(input_feature_dict)
        features["atom_to_token_idx"] = atom_to_token_idx
        cp_token_bias=getattr(module,'_lifernel_cp_sharded_token_bias_v1',None)
        if cp_token_bias is not None and not cp_token_bias.matches(pair_z):
            raise RuntimeError('CP token bias cache does not match the current rollout')
        prepared = _prepared_atom_cache["value"]
        if not cacheable or _prepared_atom_cache["key"] != atom_cache_key or prepared is None:
            # Release the previous rollout before constructing the next large
            # pair-bias set; inputs retain only the current one-slot cache.
            _prepared_atom_cache.clear()
            _prepared_atom_cache.update(key=None, value=None)
            prepared = None
            _shared_cache_stats["builds"] += 1
            # OpenDDE's rollout p_lm already includes the token-pair context,
            # but (unlike BioIR prepare_coords_cache) intentionally postpones
            # the atom-single context until each denoise step.  Add exactly
            # that missing, step-invariant part once.  Calling BioIR's complete
            # _prepare_coords here would add pair_z a second time.
            encoder = _delegate.atom_attention_encoder
            conditioned_c_l = c_l + _broadcast_token_to_atom(
                encoder.linear_no_bias_s(encoder.layernorm_s(s_trunk)),
                atom_to_token_idx,
            )
            c_l_q = _to_blocks(
                conditioned_c_l,
                int(p_lm.shape[1]),
                encoder.n_queries,
            )
            c_l_k = attn_metadata.query_to_keys(c_l_q)
            conditioned_p_lm = p_lm + encoder.linear_no_bias_cl(
                torch.relu(c_l_q[..., None, :])
            )
            conditioned_p_lm = conditioned_p_lm + encoder.linear_no_bias_cm(
                torch.relu(c_l_k[..., None, :, :])
            )
            conditioned_p_lm = conditioned_p_lm + encoder.small_mlp(conditioned_p_lm)
            if shared_cache:
                prepared = _prepare_bioir_diffusion_shared_cache(
                    _delegate, dict(pair_z=pair_z, atom_c_l=conditioned_c_l, atom_p_lm=conditioned_p_lm,
                                    attn_metadata=attn_metadata, n_token=int(s_trunk.shape[-2])),
                    features, s_inputs, s_trunk, structural_bias_context,
                    token_pair_biases=cp_token_bias)
            else:
                prepared = conditioned_c_l, conditioned_p_lm
            # One slot only: a new rollout releases the previous seed/sample
            # cache instead of accumulating large atom-pair tensors forever.
            _prepared_atom_cache.clear()
            _prepared_atom_cache.update(key=atom_cache_key if cacheable else None,
                                        value=prepared if cacheable else None,
                                        inputs=cache_inputs + (structural_bias,) if cacheable else ())
        else:
            _shared_cache_stats["hits"] += 1
        cache = prepared if shared_cache else dict(
            pair_z=pair_z, atom_c_l=prepared[0], atom_p_lm=prepared[1],
            attn_metadata=attn_metadata, n_token=int(s_trunk.shape[-2]))
        if cp_token_bias is not None:
            cache['token_pair_biases']=cp_token_bias

        def invoke_delegate():
            token = structural_bias_context.set(
                features.get("structural_pair_attn_bias")
            )
            try:
                with cp_token_bias.attention_context() if cp_token_bias is not None else nullcontext():
                    value = _delegate(
                        x_noisy,
                        t_hat_noise_level,
                        features,
                        s_inputs,
                        s_trunk,
                        z_trunk,
                        attn_metadata=attn_metadata,
                        cache=cache,
                    )
            finally:
                structural_bias_context.reset(token)
            if unbatched:
                value = value.squeeze(0)
            return _require_tensor_shape(
                value, original_delegate_inputs[0].shape, "diffusion"
            )

        result = _call_delegate_fail_closed(
            status=_status,
            label="diffusion",
            call=invoke_delegate,
        )
        if result is _DELEGATE_CONTRACT_FALLBACK:
            if cp_token_bias is not None:
                raise RuntimeError('Cannot change provider inside CP token-bias collectives')
            return _call_with_supported_kwargs(
                _original,
                *original_delegate_inputs,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
                enable_efficient_fusion=enable_efficient_fusion,
                pair_z_spec=pair_z_spec,
                atom_window_spec=atom_window_spec,
                foldcp_attention_bias=foldcp_attention_bias,
            )
        _status.active = "bioir"
        _status.reason = "full_diffusion_delegate"
        _status.last_fallback = None
        return result

    module.forward = MethodType(forward, module)
    status.active = "bioir"
    status.reason = "full_diffusion_delegate_ready"
    return True, original_forward


def release_diffusion_delegate(module: Any) -> None:
    from opendde_kernel.integrations.bioir_rollout_cache_lifetime import (
        uninstall_rollout_cache_lifetime,
    )

    uninstall_rollout_cache_lifetime(module)
    module.__dict__.pop('_lifernel_cp_sharded_token_bias_v1',None)
    module.__dict__.pop("_lifernel_bioir_diffusion_delegate_v1", None)
    module.__dict__.pop("_lifernel_bioir_diffusion_metadata_v1", None)
    module.__dict__.pop("_lifernel_bioir_diffusion_atom_cache_v1", None)
    module.__dict__.pop(
        "_lifernel_bioir_diffusion_structural_bias_context_v1", None
    )
