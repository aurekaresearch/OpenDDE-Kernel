"""The guarded H20 N537 BF16 research member; no import-time patching."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
import inspect
import json
from pathlib import Path

from opendde_kernel.integrations.scoped_method_global import scoped_method_global


CONSUMER_FILES = {
    "runner/inference.py": "bf2085ad2082e12b9a852fadf12c8b537611e8b911e9695b28a1dce60983c15a",
    "opendde/model/opendde.py": "75d5457879236f222f0829852b1da0def44df624a6c68e37c67a858a530001bb",
    "opendde/model/modules/diffusion.py": "b018278a16aac3f88126fa6786fb162963cd30ee0bfd620c91e7fcba41c6fa2f",
    "opendde/model/modules/transformer.py": "62c87b4095797fc4a4eb5de3021a104a1b036fd33d167aa31e229a0fab18454b",
    "opendde/model/utils.py": "4754c4e2d48441f06352ba6221078231ce150f901b6ee8fa3f835558ace3f98d",
}
_BIOIR_TRIMUL_SHA = "10aa965f168e803b7134461e657541ae994cd78e307920cb2d05569c245f5551"
_TRIANGLE_KEYS = ("triangle_attention", "triangle_multiplicative")


def verify_consumer(root: Path) -> bool:
    try:
        return all(sha256((root / name).read_bytes()).hexdigest() == expected
                   for name, expected in CONSUMER_FILES.items())
    except OSError:
        return False


def _check(condition, message):
    if not condition:
        raise RuntimeError("H20 medium contract: " + message)


@contextmanager
def _source_aux(module, scope, seen, torch):
    def parent(_module, args, kwargs):
        _check(tuple(args[1].shape) == (537, 537, 512) and args[1].dtype == torch.bfloat16,
               scope + " pair input")
        _check(tuple(kwargs[k] for k in _TRIANGLE_KEYS) == ("cuequivariance", "cuequivariance"),
               scope + " route")
        seen[scope] += 1
        return args, dict(kwargs, **dict.fromkeys(_TRIANGLE_KEYS, "torch"))

    def observe(signature, route, _module, args, kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _check(bound.arguments[route] == "torch", scope + " child route")
        seen[scope, route] += 1

    with ExitStack() as cleanup:
        _check(not module.training and "forward" not in vars(module), scope + " ownership")
        cleanup.callback(module.register_forward_pre_hook(parent, with_kwargs=True).remove)
        for name, child in module.named_modules():
            signature = inspect.signature(child.forward)
            keys = [key for key in _TRIANGLE_KEYS if key in signature.parameters]
            if len(keys) != 1:
                continue
            if scope == "msa" and "forward" in vars(child):
                wrapped = child.forward
                _check(wrapped.__module__ == "opendde_kernel.integrations.opendde_v1_1_1",
                       "unexpected MSA wrapper: " + name)
                source = signature.parameters["_original"].default
                _check(source == type(child).forward.__get__(child, type(child)), "MSA original")
                del child.forward
                cleanup.callback(setattr, child, "forward", wrapped)
                signature = inspect.signature(source)
            _check("forward" not in vars(child), scope + " child ownership")
            cleanup.callback(child.register_forward_pre_hook(
                partial(observe, signature, keys[0]), with_kwargs=True).remove)
        yield


class H20Medium:
    """Own prepared module bindings in one inference runner only."""

    def __init__(self, model, *, msa_experiment=False):
        self.model = model
        self.msa_experiment = msa_experiment
        self.nodes = []
        self.params = {}
        self.input_mean = None
        self.predict_count = 0

    def prepare(self):
        import torch
        from opendde_kernel.integrations.opendde_bioir_modules import install_pairformer_delegate
        from opendde_kernel.integrations.stable_atom_aggregation import install_stable_atom_aggregation
        from opendde_kernel.ops.stable_atom_to_token import stable_mean

        model = self.model
        _check(not model.training, "inference-only model")
        stack = model.pairformer_stack
        _check(not hasattr(stack, "_lifernel_bioir_pairformer_delegate_v1"), "main stack ownership")
        installed, old = install_pairformer_delegate(root_model=model, stack=stack, site="pairformer_stack")
        _check(installed and old is not None, "BioIR main delegate refused")
        target = stack._lifernel_bioir_pairformer_delegate_v1
        _check(len(stack.blocks) == len(target.layers) == 48, "48 main blocks")
        for source, dest in zip(stack.blocks, target.layers, strict=True):
            for key in ("tri_mul_in", "tri_mul_out"):
                original = getattr(source, key).layer_norm_in
                node = getattr(dest, key)
                norm = node.norm_in
                weight, bias = norm.weight, norm.bias
                _check(type(original).__name__ == "OpenFoldLayerNorm" and original.c_in == (512,)
                       and not node.training and original.eps == node.eps, "normalizer semantics")
                _check(weight.shape == bias.shape == (512,) and weight.dtype == bias.dtype == torch.bfloat16,
                       "BF16 affine")
                _check(torch.equal(weight, original.weight.to(torch.bfloat16))
                       and torch.equal(bias, original.bias.to(torch.bfloat16)), "affine conversion")
                _check(id(weight) not in self.params, "shared affine")
                self.params[id(weight)] = (weight, bias, original.eps)
                self.nodes.append(node)
        implementation = self.nodes[0]._forward_impl.__func__
        _check(sha256(Path(implementation.__code__.co_filename).read_bytes()).hexdigest() ==
               _BIOIR_TRIMUL_SHA, "BioIR TriMul source")
        self.norm_function = implementation.__globals__["layer_norm_transpose"]
        _check(self.norm_function.__module__ == "bionemo_ir.dsl_kernels.triton.fused_layer_norm_transpose",
               "BioIR input norm")
        self.input_mean = install_stable_atom_aggregation(model, stable_mean)
        if self.msa_experiment:
            from opendde_kernel.integrations.opendde_bioir_modules import install_msa_delegate

            installed, _ = install_msa_delegate(root_model=model, module=model.msa_module, site="msa_module")
            _check(installed, "experimental BioIR MSA refused")

    def call(self, invoke, data):
        import torch
        import torch.nn.functional as F
        from opendde_kernel.integrations.opendde_bioir_modules import bioir_module_report
        from opendde_kernel.ops.converged_ordered_mean import RequestPlan, ordered_mean

        shape = tuple(data[k] for k in ("N_token", "N_atom", "N_msa"))
        _check(shape == (537, 4164, 11684), "actual fixture geometry")
        _check(int(data["input_feature_dict"]["inference_seed"]) == 101, "actual seed")
        if self.input_mean is None:
            self.prepare()
        stats = Counter()
        plan = RequestPlan()
        encoder = self.model.diffusion_module.atom_attention_encoder
        _check(encoder is not self.model.input_embedder.atom_attention_encoder,
               "independent diffusion encoder")

        def mean(x_atom, atom_to_token_idx, n_token=None, reduce="mean"):
            _check(tuple(x_atom.shape) == (1, 4164, 768) and n_token == 1027 and reduce == "mean",
                   "diffusion encoder mean geometry")
            out = ordered_mean(x_atom, atom_to_token_idx, n_token, plan)
            stats["diffusion_mean"] += 1
            return out

        def norm(x, weight, bias, *args, **options):
            entry = self.params.get(id(weight))
            if entry is None:
                return self.norm_function(x, weight, bias, *args, **options)
            original_weight, original_bias, eps = entry
            _check(weight is original_weight and bias is original_bias and not args, "normalizer affine")
            _check(tuple(x.shape) == (1, 537, 537, 512) and x.dtype == torch.bfloat16
                   and x.is_cuda and not torch.is_grad_enabled(), "normalizer geometry")
            _check(options == dict(eps=eps, layout="bijd->bijd", token_pad_multiple=-1),
                   "normalizer options")
            stats["main_input_norm", id(weight)] += 1
            with torch.amp.autocast("cuda", enabled=False):
                return F.layer_norm(x[0], (512,), weight, bias, eps).unsqueeze(0)

        before = self.input_mean.calls
        with ExitStack() as cleanup:
            cleanup.enter_context(scoped_method_global([encoder], "forward", "aggregate_atom_to_token", mean))
            cleanup.enter_context(scoped_method_global(self.nodes, "_forward_impl", "layer_norm_transpose", norm))
            cleanup.enter_context(_source_aux(self.model.template_embedder, "template", stats, torch))
            if not self.msa_experiment:
                cleanup.enter_context(_source_aux(self.model.msa_module, "msa", stats, torch))
            result = invoke()
            plan.verify(torch.equal)
        self.predict_count += 1
        _check(stats["diffusion_mean"] == 200
               and all(stats["main_input_norm", key] == 10 for key in self.params),
               "diffusion and main call coverage")
        _check(self.input_mean.calls > before, "input encoder mean did not execute")
        for name in ("template",) if self.msa_experiment else ("template", "msa"):
            _check(stats[name] == 10 and all(stats[name, key] > 0 for key in _TRIANGLE_KEYS),
                   name + " call coverage")
        active = {x["site"]: x for x in bioir_module_report(self.model)}
        sites = ("pairformer_stack", "msa_module") if self.msa_experiment else ("pairformer_stack",)
        for name in sites:
            row = active[name]
            _check(row["active"] == "bioir" and row["calls"] == 10 * self.predict_count
                   and row["fallbacks"] == 0, name + " delegate did not execute")
        print("CONVERGED_H20=" + json.dumps(dict(
            prediction=self.predict_count, diffusion_mean=stats["diffusion_mean"],
            plan_builds=plan.builds, plan_hits=plan.hits,
            main_input_norm=sum(stats["main_input_norm", key] for key in self.params),
            msa="bioir-experimental" if self.msa_experiment else "source",
        ), sort_keys=True), flush=True)
        return result
