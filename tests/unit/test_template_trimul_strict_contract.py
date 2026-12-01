"""Source/host metadata contracts only; no Torch/CUDA execution."""
import ast
import functools
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parents[2]
MEMBER = ROOT / "src/opendde_kernel/ops/template_trimul_strict.py"
KERNEL = ROOT / "src/opendde_kernel/ops/template_trimul_strict_epilogue.py"
INSTALL = ROOT / "src/opendde_kernel/ops/template_trimul_precision.py"


def load_metadata():
    tree = ast.parse(MEMBER.read_text())
    names = {"_metadata", "_parameter_signature", "StrictTemplateTriMulMember"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    nodes.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    namespace = {"_LINEARS": ("ga", "gb", "pa", "pb", "z", "g"),
                 "torch": SimpleNamespace(cat=lambda values, dim: (object(), tuple(values)))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(MEMBER), "exec"), namespace)
    return namespace


class Tensor:
    def __init__(self):
        self.pointer, self.storage, self._version = 100, 90, 0
        self.device, self.dtype, self.shape = "cuda:0", "bf16", (64, 64)
        self.strides, self.offset = (64, 1), 0
    def data_ptr(self): return self.pointer
    def untyped_storage(self): return SimpleNamespace(data_ptr=lambda: self.storage)
    def stride(self): return self.strides
    def storage_offset(self): return self.offset
    def detach(self): return self


class StrictSourceContract(unittest.TestCase):
    def test_rows_and_output_count_are_runtime_not_constexpr(self):
        tree = ast.parse(KERNEL.read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        for name, argname in (("gate_pack", "M"), ("gate_output", "N")):
            node = functions[name]
            self.assertIsNone(next(arg for arg in node.args.args if arg.arg == argname).annotation)
            self.assertIn("do_not_specialize", ast.unparse(node.decorator_list[0]))
            self.assertIn("tl.int64", ast.unparse(node))
        self.assertIn("enable_fp_fusion=False", MEMBER.read_text())

    def test_all_metadata_fields_and_identity_participate(self):
        metadata = load_metadata()["_metadata"]
        for field, value in (("pointer", 101), ("storage", 91), ("_version", 1), ("device", "cuda:1"),
                             ("dtype", "fp32"), ("shape", (32, 128)), ("strides", (1, 64)), ("offset", 1)):
            tensor = Tensor()
            key = metadata(tensor)
            setattr(tensor, field, value)
            self.assertNotEqual(metadata(tensor), key)
        first, second = Tensor(), Tensor()  # retain both: metadata alone cannot prevent id reuse
        self.assertNotEqual(metadata(first), metadata(second))

    def test_cache_holds_parameters_and_rebuilds_without_mutation(self):
        namespace = load_metadata()
        weights = {name: Tensor() for name in namespace["_LINEARS"]}
        module = SimpleNamespace(**{name: SimpleNamespace(weight=value) for name, value in weights.items()})
        module.named_parameters = lambda: tuple(weights.items())
        module.parameters = lambda: tuple(weights.values())
        member = namespace["StrictTemplateTriMulMember"](module)
        packed = member._packed_weights()
        for _ in range(200): self.assertIs(member._packed_weights(), packed)
        self.assertEqual(member.builds, 1)
        self.assertEqual(member.parameters, tuple(weights.values()))
        weights["ga"]._version += 1
        self.assertIsNot(member._packed_weights(), packed)
        self.assertEqual(member.builds, 2)
        old = weights["ga"]
        weights["ga"] = Tensor()
        module.ga.weight = weights["ga"]
        member._packed_weights()
        self.assertEqual(member.builds, 3)
        self.assertTrue(all(value is not old for value in member.parameters))

    def test_default_install_is_affine_and_strict_decline_does_not_call_prior(self):
        tree = ast.parse(INSTALL.read_text())
        installer = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("install_"))
        self.assertEqual(installer.args.kw_defaults[0].value, "affine")
        source = ast.unparse(installer)
        self.assertIn("strict_fallbacks", source)
        self.assertIn("cuequivariance_affine", source)
        for call in (node for node in ast.walk(installer) if isinstance(node, ast.Call)):
            self.assertFalse(any(keyword.arg == "triangle_multiplicative" and isinstance(keyword.value, ast.Constant)
                                 and keyword.value.value == "torch" for keyword in call.keywords))

    def test_actual_row_installer_ownership_cannot_be_forged_by_wraps(self):
        row_source = ROOT / "src/opendde_kernel/ops/row_layer_norm.py"
        installer = next(node for node in ast.parse(row_source.read_text()).body
                         if isinstance(node, ast.FunctionDef) and node.name == "install_row_layer_norms")
        token = object()
        row_namespace = {"triton": object(), "enabled": lambda: True,
                         "_is_layer_norm_module": lambda value: True, "_ROW_LN_WRAPPER_TOKEN": token}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[installer], type_ignores=[])), str(row_source), "exec"), row_namespace)
        norm_type = type("OpenFoldLayerNorm", (), {"__module__": "opendde.model.triangular.layers",
                                                  "forward": lambda self, value: value,
                                                  "modules": lambda self: (self,),
                                                  "named_modules": lambda self: (("", self),)})
        norm = norm_type()
        installed = row_namespace["install_row_layer_norms"](norm)
        self.assertEqual(len(installed), 1)
        owned = norm.forward
        row_stub = ModuleType("opendde_kernel.ops.row_layer_norm")
        row_stub._ROW_LN_WRAPPER_TOKEN = token
        helper = next(node for node in ast.parse(MEMBER.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "_native_norm_forward_owned")
        namespace = {"__package__": "opendde_kernel.ops", "Any": object}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), str(MEMBER), "exec"), namespace)
        with patch.dict("sys.modules", {"opendde_kernel.ops.row_layer_norm": row_stub}):
            self.assertTrue(namespace["_native_norm_forward_owned"](norm, norm_type))
            @functools.wraps(owned.__func__)
            def foreign(self, value): return owned(value)
            norm.forward = MethodType(foreign, norm)
            self.assertFalse(namespace["_native_norm_forward_owned"](norm, norm_type))
            norm.forward = owned
            owned.__func__._opendde_row_ln_round_affine = False
            self.assertFalse(namespace["_native_norm_forward_owned"](norm, norm_type))


if __name__ == "__main__":
    unittest.main()
