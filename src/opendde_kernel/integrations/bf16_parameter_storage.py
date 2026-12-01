"""Explicit inference parameter-storage policy; buffers and compute policy stay separate."""

from collections import Counter

import torch


def convert_all_parameters(model):
    if model.training:
        raise ValueError("all-BF16 candidate requires model.eval()")
    parameters = list(model.named_parameters())
    owners = {}
    for name, p in parameters:
        if (
            p.grad is not None
            or p.is_complex()
            or p.is_meta
            or p.layout != torch.strided
        ):
            raise ValueError("unsupported inference parameter: " + name)
        if p.is_floating_point():
            key = (p.device, p.untyped_storage().data_ptr())
            if p.numel() and key in owners and owners[key] is not p:
                raise ValueError("distinct parameters share storage: " + name)
            owners[key] = p
    before = Counter(str(p.dtype) for _, p in parameters)
    records = []
    with torch.no_grad():
        for name, p in parameters:
            old_dtype = str(p.dtype)
            if p.is_floating_point():
                p.data = p.detach().to(dtype=torch.bfloat16)
            records.append(
                {
                    "name": name,
                    "shape": list(p.shape),
                    "stride": list(p.stride()),
                    "source_dtype": old_dtype,
                    "dtype": str(p.dtype),
                    "numel": p.numel(),
                }
            )
    assert all(
        p.dtype == torch.bfloat16 for _, p in parameters if p.is_floating_point()
    )
    return {
        "policy": "all-floating-parameters-bf16-v1",
        "parameters": len(parameters),
        "parameter_numel": sum(p.numel() for _, p in parameters),
        "before": dict(before),
        "after": dict(Counter(str(p.dtype) for _, p in parameters)),
        "buffers": "unchanged",
        "compute": "unchanged existing autocast/explicit FP32 regions",
        "records": records,
    }


class FP32ComputeAdapters:
    """Instance-local inference adapters; restore removes adapters, not weight rounding."""

    def __init__(self, model):
        from types import MethodType

        self._installed = []
        self._sensitive_methods = []
        self.calls = Counter()
        self.temporary_fp32_bytes = Counter()
        candidates = []
        confidence = []
        for name, module in model.named_modules():
            cls = type(module)
            if (
                cls.__module__ == "opendde.model.modules.confidence"
                and cls.__name__ == "ConfidenceHead"
            ):
                confidence.append((name, module, _confidence_fp32_method(module)))
            openfold = cls.__module__ == "opendde.model.triangular.layers"
            primitive_linear = (
                cls.__module__ == "opendde.model.modules.primitives"
                and cls.__name__ in {"Linear", "BiasInitLinear"}
            )
            linear = (
                cls is torch.nn.Linear
                or (openfold and cls.__name__ == "OpenfoldLinear")
                or primitive_linear
            )
            norm = cls is torch.nn.LayerNorm or (
                openfold and cls.__name__ == "OpenFoldLayerNorm"
            )
            if not (linear or norm):
                continue
            prior = module.__dict__.get("forward", None)
            original = module.forward
            if getattr(original, "__func__", None) is not cls.forward:
                raise ValueError("unknown instance forward contract: " + name)
            candidates.append((name, module, linear, prior, original))
        for name, module, linear, prior, original in candidates:

            def forward(
                m, *args, _name=name, _linear=linear, _original=original, **kwargs
            ):
                if len(args) == 1 and not kwargs:
                    x = args[0]
                elif (
                    not args
                    and len(kwargs) == 1
                    and ("input" in kwargs or "x" in kwargs)
                ):
                    x = next(iter(kwargs.values()))
                else:
                    raise TypeError("expected exactly one input tensor")
                if m.training or torch.is_grad_enabled():
                    raise RuntimeError("BF16 parameter adapters are inference-only")
                precision = getattr(m, "precision", None) if _linear else None
                explicit_fp32 = precision == torch.float32
                needs_fp32 = x.dtype == torch.float32 and (
                    not _linear or not torch.is_autocast_enabled(x.device.type)
                )
                if explicit_fp32:
                    self._record(_name, m)
                    return _original(x)
                if not needs_fp32 or (precision is not None):
                    return _original(x)
                self._record(_name, m)
                weight = (
                    m.weight.to(dtype=torch.float32) if m.weight is not None else None
                )
                bias = m.bias.to(dtype=torch.float32) if m.bias is not None else None
                if _linear:
                    return torch.nn.functional.linear(x, weight, bias)
                shape = m.c_in if hasattr(m, "c_in") else m.normalized_shape
                return torch.nn.functional.layer_norm(x, shape, weight, bias, m.eps)

            installed = MethodType(forward, module)
            module.forward = installed
            self._installed.append((module, prior, installed))
        for name, module, patched in confidence:
            method_name = "memory_efficient_forward"
            prior = module.__dict__.get(method_name, None)

            def confidence_forward(m, *args, _name=name, _patched=patched, **kwargs):
                if m.training or torch.is_grad_enabled():
                    raise RuntimeError("BF16 parameter adapters are inference-only")
                import inspect

                bound = inspect.signature(_patched).bind(m, *args, **kwargs)
                bound.apply_defaults()
                for flag, parameter_name in (
                    ("compute_plddt", "plddt_weight"),
                    ("compute_resolved", "resolved_weight"),
                ):
                    if bound.arguments[flag]:
                        parameter = getattr(m, parameter_name)
                        key = _name + "." + parameter_name
                        self.calls[key] += 1
                        if parameter.dtype != torch.float32:
                            self.temporary_fp32_bytes[key] += parameter.numel() * 4
                return _patched(m, *args, **kwargs)

            installed = MethodType(confidence_forward, module)
            setattr(module, method_name, installed)
            self._sensitive_methods.append((module, method_name, prior, installed))

    def _record(self, name, module):
        self.calls[name] += 1
        self.temporary_fp32_bytes[name] += sum(
            p.numel() * 4
            for p in (module.weight, module.bias)
            if p is not None and p.dtype != torch.float32
        )

    def report(self):
        return {
            "installed": len(self._installed),
            "sensitive_methods": len(self._sensitive_methods),
            "fp32_calls": dict(self.calls),
            "temporary_fp32_bytes_cumulative": dict(self.temporary_fp32_bytes),
            "byte_scope": "Python executions including graph capture; excludes graph replay; sum of cast output bytes, not peak memory",
        }

    def restore(self):
        # Do not overwrite a later owner (for example kernel preparation).
        changed = [
            m for m, _, installed in self._installed if m.forward is not installed
        ]
        changed.extend(
            m
            for m, attr, _, installed in self._sensitive_methods
            if getattr(m, attr) is not installed
        )
        if changed:
            raise RuntimeError(
                "adapter forward changed by another owner; restore that owner first"
            )
        for module, prior, _ in reversed(self._installed):
            if prior is None:
                del module.forward
            else:
                module.forward = prior
        self._installed.clear()
        for module, attr, prior, _ in reversed(self._sensitive_methods):
            if prior is None:
                delattr(module, attr)
            else:
                setattr(module, attr, prior)
        self._sensitive_methods.clear()


def parameter_fingerprint(model):
    """Full logical parameter bytes, names, dtypes and shapes in deterministic order."""
    import hashlib
    import json

    digest = hashlib.sha256()
    rows = []
    for name, parameter in model.named_parameters():
        value = parameter.detach().to("cpu").contiguous()
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        row = {
            "name": name,
            "dtype": str(parameter.dtype),
            "shape": list(parameter.shape),
            "stride": list(parameter.stride()),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        digest.update(json.dumps(row, sort_keys=True).encode())
        rows.append(row)
    return {"sha256": digest.hexdigest(), "parameters": rows}


def _confidence_fp32_method(module):
    """Copy the exact consumer method, changing only two direct weight operands."""
    import ast
    import inspect
    import textwrap

    original = module.memory_efficient_forward
    if getattr(original, "__func__", None) is not type(module).memory_efficient_forward:
        raise ValueError("unknown confidence method override")
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))

    class CastWeights(ast.NodeTransformer):
        def __init__(self):
            self.seen = []

        def visit_Subscript(self, node):
            node = self.generic_visit(node)
            value = node.value
            if (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id == "self"
                and value.attr in {"plddt_weight", "resolved_weight"}
            ):
                self.seen.append(value.attr)
                node.value = ast.Call(
                    func=ast.Attribute(value=value, attr="to", ctx=ast.Load()),
                    args=[],
                    keywords=[
                        ast.keyword(
                            arg="dtype",
                            value=ast.Attribute(
                                value=ast.Name(id="torch", ctx=ast.Load()),
                                attr="float32",
                                ctx=ast.Load(),
                            ),
                        )
                    ],
                )
            return node

    transform = CastWeights()
    tree = transform.visit(tree)
    if sorted(transform.seen) != ["plddt_weight", "resolved_weight"]:
        raise ValueError("confidence direct-weight contract changed")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__func__.__globals__)
    # Compile only the installed consumer method after the two verified operand
    # rewrites above; this API accepts no external source string.
    exec(compile(tree, original.__func__.__code__.co_filename, "exec"), namespace)  # noqa: S102
    patched = namespace[original.__func__.__name__]
    patched.__module__ = original.__module__
    return patched
