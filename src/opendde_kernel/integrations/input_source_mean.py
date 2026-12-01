"""Instance-owned input aggregation policy shared by local and CP inference.

No reference tensors, parameter edits, global replacement or diffusion-policy
changes. The ordered member retains BF16 rounding after every addition/divide.
Unsupported contracts retain the original implementation with explicit telemetry.
"""
from importlib import import_module
from types import FunctionType, MethodType


class InputSourceMeanBinding:
    def __init__(self, model, torch, ordered_factory=None, *, strict=False):
        available = True
        if ordered_factory is None:
            member = import_module("opendde_kernel.ops.source_ordered_mean")
            ordered_factory = member.SourceOrderedMean
            available = getattr(member, "triton", True) is not None
        encoder = model.input_embedder.atom_attention_encoder
        original = encoder.forward
        fn = getattr(original, "__func__", None)
        if (type(encoder).__name__ != "AtomAttentionEncoder"
                or not isinstance(fn, FunctionType) or fn.__closure__ is not None
                or "aggregate_atom_to_token" not in fn.__globals__):
            raise RuntimeError("input source mean cannot bind the original encoder")
        aggregate = fn.__globals__["aggregate_atom_to_token"]
        ordered = ordered_factory()
        self.calls = self.fallbacks = self.skipped_grad_calls = 0

        def mean(x_atom, atom_to_token_idx, n_token=None, reduce="mean"):
            x, ids = x_atom, atom_to_token_idx
            if model.training or encoder.training or torch.is_grad_enabled():
                self.skipped_grad_calls += 1
                return aggregate(x, ids, n_token, reduce)
            eligible = (available and x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
                        and ids.ndim == 1 and ids.device == x.device
                        and ids.numel() == x.shape[-2]
                        and ids.dtype in (torch.int32, torch.int64) and reduce == "mean")
            if not eligible:
                if strict:
                    raise RuntimeError("input source mean missed its exact inference contract")
                self.fallbacks += 1
                print("LIFERNEL_CP_INPUT_SOURCE_MEAN fallback=unsupported_contract", flush=True)
                return aggregate(x, ids, n_token, reduce)
            result = ordered(x, ids, n_token, reduce)
            self.calls += 1
            print("LIFERNEL_CP_INPUT_SOURCE_MEAN "
                  f"calls={self.calls} table_builds={ordered.table_builds} "
                  f"shape={tuple(result.shape)} dtype={result.dtype}", flush=True)
            return result

        clone = FunctionType(fn.__code__, dict(fn.__globals__, aggregate_atom_to_token=mean),
                             fn.__name__, fn.__defaults__, fn.__closure__)
        clone.__kwdefaults__ = fn.__kwdefaults__
        clone.__annotations__ = fn.__annotations__
        self.encoder, self.original, self.ordered = encoder, original, ordered
        self.installed = MethodType(clone, encoder)
        encoder.forward = self.installed

    def report(self):
        return dict(calls=self.calls, fallbacks=self.fallbacks,
                    skipped_grad_calls=self.skipped_grad_calls,
                    table_builds=self.ordered.table_builds,
                    policy="input_only_BF16_source_order")

    def restore(self):
        if self.encoder.forward is not self.installed:
            raise RuntimeError("input source mean ownership changed")
        self.encoder.forward = self.original
