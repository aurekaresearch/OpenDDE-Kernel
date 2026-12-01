"""Opt-in steady-state forward profiler for the real OpenDDE runner."""

from __future__ import annotations

import os
import types
from pathlib import Path


def install_forward_profile(model) -> None:
    trace_value = os.environ.get("LIFERNEL_PROFILE_FORWARD_TRACE", "")
    if not trace_value or hasattr(model, "_lifernel_forward_profile_v1"):
        return

    import torch

    component_leaves = {
        "input_embedder",
        "msa_module",
        "template_embedder",
        "pairformer_stack",
        "tri_mul_out",
        "tri_mul_in",
        "tri_att_start",
        "tri_att_end",
        "pair_transition",
        "diffusion_module",
        "confidence_head",
        "distogram_head",
    }
    wrapped = []
    for name, module in model.named_modules():
        leaf_name = name.rsplit(".", 1)[-1]
        diffusion_leaf = (
            "diffusion_module" in name
            and leaf_name
            in {
                "diffusion_conditioning",
                "atom_attention_encoder",
                "diffusion_transformer",
                "atom_attention_decoder",
                "attention_pair_bias",
                "conditioned_transition_block",
                "layernorm_a",
                "layernorm_kv",
                "layernorm_z",
                "linear_nobias_z",
                "attention",
                "linear_q",
                "linear_k",
                "linear_v",
                "linear_g",
                "linear_o",
                "linear_a_last",
            }
        )
        pairformer_leaf = (
            "pairformer_stack" in name
            and leaf_name
            in {
                "layer_norm",
                "linear",
                "mha",
                "linear_q",
                "linear_k",
                "linear_v",
                "linear_g",
                "linear_o",
            }
        )
        if not name or (
            leaf_name not in component_leaves
            and not diffusion_leaf
            and not pairformer_leaf
        ):
            continue
        original = module.forward

        def profiled_component(
            self, *args, __original=original, __name=name, **kwargs
        ):
            with torch.profiler.record_function(f"lifernel_component::{__name}"):
                return __original(*args, **kwargs)

        module.forward = types.MethodType(profiled_component, module)
        wrapped.append((module, original))

    trace_path = Path(trace_value).expanduser()
    table_path = trace_path.with_suffix(".txt")
    profile_call = int(os.environ.get("LIFERNEL_PROFILE_FORWARD_CALL", "3"))
    original_model_forward = model.forward
    state = {"calls": 0}

    def profiled_model(self, *args, **kwargs):
        state["calls"] += 1
        if state["calls"] != profile_call:
            return original_model_forward(*args, **kwargs)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.profiler.profile(
            activities=(
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            output = original_model_forward(*args, **kwargs)
        profiler.export_chrome_trace(str(trace_path))
        table_path.write_text(
            profiler.key_averages().table(
                sort_by="cuda_time_total",
                row_limit=300,
                max_name_column_width=180,
            ),
            encoding="utf-8",
        )
        return output

    model.forward = types.MethodType(profiled_model, model)
    model._lifernel_forward_profile_v1 = {
        "original_model_forward": original_model_forward,
        "wrapped": wrapped,
    }
