"""Dependency-free call-boundary regression, not a tensor numerical test."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class CrossAttentionContractTests(unittest.TestCase):
    def test_module_fallback_passes_normalized_query_to_kv_norm(self):
        self._exercise("_run_block_inference_modules")

    def test_generic_path_passes_normalized_query_to_kv_norm(self):
        self._exercise("_run_block")

    def _exercise(self, function_name):
        path = Path(__file__).parents[2] / "src/opendde_kernel/integrations/opendde_diffusion_fusion.py"
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == function_name)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                 function], type_ignores=[])
        calls = []

        class Projection:
            dtype = "fp32"
            device = "cpu"

            def transpose(self, *_):
                return self

        class Norm:
            def __init__(self, scale, bias):
                self.scale, self.bias = scale, bias

            def __call__(self, *args, **kwargs):
                value = kwargs["a"] if "a" in kwargs else args[0]
                return self.scale * value + self.bias

        def prepare(q_x, kv_x, apply_scale):
            calls.append((q_x, kv_x, apply_scale))
            return Projection(), Projection(), Projection()

        class Attention:
            _prep_qkv = staticmethod(prepare)
            _wrap_up = staticmethod(lambda *_: 0)

            def __call__(self, q_x, kv_x, attn_bias):
                calls.append((q_x, kv_x, True))
                return 0

        fake_torch = ModuleType("torch")
        fake_nn = ModuleType("torch.nn")
        fake_functional = ModuleType("torch.nn.functional")
        fake_functional.scaled_dot_product_attention = lambda **_: Projection()
        fake_torch.sigmoid = lambda _: 1
        fake_torch.nn = fake_nn
        fake_nn.functional = fake_functional
        globals_ = {"_sdpa_context": lambda _: nullcontext()}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), globals_)
        run = globals_[function.name]
        for has_s in (True, False):
            with self.subTest(has_s=has_s):
                calls.clear()
                apb = SimpleNamespace(
                    has_s=has_s, cross_attention_mode=True,
                    layernorm_a=Norm(2, 1), layernorm_kv=Norm(3, -4),
                    _align_bias_to_query=lambda bias, query, n_pair_dims: bias,
                    linear_a_last=lambda _: 0,
                    attention=Attention(),
                )
                block = SimpleNamespace(attention_pair_bias=apb, residual_path=lambda x: x,
                                        conditioned_transition_block=lambda **_: 0)
                with patch.dict("sys.modules", {"torch": fake_torch, "torch.nn": fake_nn,
                                                "torch.nn.functional": fake_functional}):
                    args = (block, 5, 7, Projection())
                    if function_name == "_run_block":
                        args += (None,)
                    self.assertEqual(run(*args), 5)
                # Native AttentionPairBias first computes q=LN(a), then kv=LN(q).
                # The former bug fed raw a=5 into the second norm, yielding11.
                self.assertEqual(calls, [(11, 29, True)])


if __name__ == "__main__":
    unittest.main()
