"""Real CPU Torch tensor tests plus stdlib-only instance-lifecycle contracts."""

import ast
import dis
import functools
import inspect
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BINDER = ROOT / "src/opendde_kernel/integrations/stable_diffusion_aggregation.py"
BASE = ROOT / "src/opendde_kernel/integrations/stable_atom_aggregation.py"


class Declined(RuntimeError):
    pass


class Plan:
    def __init__(self):
        self.builds, self.hits, self.verified = 0, 0, False

    def verify(self, same):
        self.verified = True


def aggregate_atom_to_token(x_atom, atom_to_token_idx, n_token=None, reduce="mean"):
    return x_atom


class Module:
    training = False

    def modules(self):
        yield self


class Encoder(Module):
    has_coords = True

    def forward(self, x, index, n_token):
        return aggregate_atom_to_token(x, index, n_token, "mean")


class Diffusion(Module):
    def __init__(self):
        self.atom_attention_encoder = Encoder()

    def f_forward(self, x, index, n_token):
        return self.atom_attention_encoder.forward(x, index, n_token)


class Model(Module):
    def __init__(self):
        self.diffusion_module = Diffusion()

    def forward(self, x, index, n_token):
        return self.diffusion_module.f_forward(x, index, n_token)

    def named_modules(self, remove_duplicate=True):
        yield "", self
        yield "diffusion_module", self.diffusion_module
        yield "diffusion_module.atom_attention_encoder", self.diffusion_module.atom_attention_encoder

    def modules(self):
        return (module for _, module in self.named_modules())


def load_stdlib_binding():
    """Execute only reviewed declarations, replacing Torch/tensor arithmetic."""
    namespace = {"__name__": __name__, "Any": Any, "dataclass": dataclass, "field": field,
                 "dis": dis, "functools": functools, "inspect": inspect, "FunctionType": FunctionType,
                 "MethodType": MethodType, "_ABSENT": object(), "RequestPlan": Plan,
                 "StableAtomAggregationDeclined": Declined, "ordered_diffusion_mean": None}
    for path, wanted in ((BASE, {"_compiled", "_compiling"}),
                         (BINDER, {"StableDiffusionAggregationBinding", "install_stable_diffusion_atom_aggregation"})):
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace["install_stable_diffusion_atom_aggregation"]


class LifecycleContracts(unittest.TestCase):
    def setUp(self):
        self.grad = False
        self.compiling = False
        self.torch = SimpleNamespace(nn=SimpleNamespace(Module=Module),
            is_grad_enabled=lambda: self.grad, equal=lambda a, b: a == b,
            compiler=SimpleNamespace(is_compiling=lambda: self.compiling))
        self.patch = mock.patch.dict(sys.modules, torch=self.torch)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.install = load_stdlib_binding()

    def mean(self, x, index, n, plan, *, stats):
        stats["mock"] = stats.get("mock", 0) + 1
        return x

    def test_two_requests_one_instance_no_global_patch_and_restore(self):
        model = Model()
        global_original = aggregate_atom_to_token
        binding = self.install(model, self.mean)
        self.assertEqual(model.forward(7, [0], 1), 7)
        first = dict(binding.last_request)
        self.assertEqual(model.forward(8, [0], 1), 8)
        self.assertEqual(binding.completed_requests, 2)
        self.assertEqual(binding.calls, 2)
        self.assertTrue(first["verified"])
        self.assertIsNone(binding.plan)
        self.assertIs(aggregate_atom_to_token, global_original)
        binding.restore()
        self.assertNotIn("forward", model.__dict__)
        self.assertNotIn("forward", model.diffusion_module.atom_attention_encoder.__dict__)
        binding.restore()

    def test_failed_mean_clears_request_and_does_not_claim_completion(self):
        def failing(*args, **kwargs):
            raise RuntimeError("synthetic mean failure")
        model = Model()
        binding = self.install(model, failing)
        with self.assertRaisesRegex(RuntimeError, "synthetic mean"):
            model.forward(1, [0], 1)
        self.assertIsNone(binding.plan)
        self.assertEqual(binding.completed_requests, 0)
        self.assertFalse(binding.last_request["verified"])
        binding.restore()

    def test_grad_training_compiled_and_double_install_decline(self):
        for mode in ("grad", "training", "compiled"):
            model = Model()
            binding = self.install(model, self.mean)
            self.grad, self.compiling = mode == "grad", mode == "compiled"
            model.training = mode == "training"
            with self.subTest(mode=mode), self.assertRaises(Declined):
                model.forward(1, [0], 1)
            self.grad = self.compiling = model.training = False
            with self.assertRaises(Declined):
                self.install(model, self.mean)
            binding.restore()

    def test_ownership_change_refuses_execution_and_atomic_restore(self):
        model = Model()
        binding = self.install(model, self.mean)
        replacement = lambda *args: None
        encoder = model.diffusion_module.atom_attention_encoder
        encoder.forward = replacement
        with self.assertRaisesRegex(Declined, "ownership"):
            model.forward(1, [0], 1)
        with self.assertRaisesRegex(Declined, "ownership"):
            binding.restore()
        self.assertIs(encoder.forward, replacement)
        self.assertIs(model.__dict__["forward"], binding.installed_model_forward)

    def test_no_import_activation_and_no_fixture_hardware_or_seed_branch(self):
        tree = ast.parse(BINDER.read_text())
        for node in tree.body:
            if isinstance(node, ast.Expr):
                self.assertIsInstance(node.value, ast.Constant)  # module docstring only
                self.assertIsInstance(node.value.value, str)
        source = BINDER.read_text()
        for marker in ("N537", "N998", "H20", "SM90", "seed101", "InferenceRunner"):
            self.assertNotIn(marker, source)

    def test_bioir_whole_delegate_is_explicitly_unsupported(self):
        model = Model()
        model.diffusion_module._lifernel_bioir_diffusion_delegate_v1 = object()
        with self.assertRaisesRegex(Declined, "bioir_delegate"):
            self.install(model, self.mean)
        self.assertNotIn("forward", model.__dict__)

    def test_bypassed_encoder_refuses_success_and_preserves_previous_forward(self):
        model = Model()
        previous = MethodType(lambda self, *args: 9, model)
        model.forward = previous
        binding = self.install(model, self.mean)
        with self.assertRaisesRegex(Declined, "not_executed"):
            model.forward(1, [0], 1)
        self.assertEqual(binding.completed_requests, 0)
        self.assertIsNone(binding.plan)
        binding.restore()
        self.assertIs(model.__dict__["forward"], previous)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "real Torch CPU missing; tensor tests NOT executed")
class TensorContracts(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "src"))
        from opendde_kernel.ops.converged_ordered_mean import RequestPlan
        from opendde_kernel.ops.stable_diffusion_atom_to_token import (
            ordered_diffusion_mean,
        )
        self.mean, self.Plan = ordered_diffusion_mean, RequestPlan

    def test_batch_five_source_order_fp32_and_zero_empty_tokens(self):
        x = torch.tensor([[[256.0], [1.0], [-256.0], [4.0]]], dtype=torch.bfloat16).repeat(5, 1, 1)
        index = torch.tensor([0, 0, 0, 1])
        stats = {}
        with torch.no_grad():
            value = self.mean(x, index, 3, self.Plan(), stats=stats)
        expected = torch.tensor([[[1.0 / 3], [4.0], [0.0]]], dtype=torch.bfloat16).repeat(5, 1, 1)
        self.assertTrue(torch.equal(value, expected))
        self.assertEqual(stats, {"torch_fp32_source_order": 1})

    def test_noncontiguous_batch_and_inferred_token_count(self):
        x = torch.arange(60, dtype=torch.float32).bfloat16().reshape(5, 3, 4)[:, :, ::2]
        index = torch.tensor([1, 0, 1], dtype=torch.int32)
        with torch.no_grad():
            value = self.mean(x, index, None, self.Plan())
        self.assertTrue(torch.equal(value[:, 0], x[:, 1]))
        self.assertTrue(torch.equal(value[:, 1], ((x[:, 0].float() + x[:, 2].float()) / 2).bfloat16()))

    def test_bad_dtype_shape_count_and_grad_fail_closed(self):
        from opendde_kernel.arch import Unsupported
        x, index = torch.ones(5, 3, 2, dtype=torch.bfloat16), torch.tensor([0, 0, 1])
        with self.assertRaises(Unsupported):
            self.mean(x, index, 2, self.Plan())
        with torch.no_grad():
            for values, mapping, n in ((x.float(), index, 2), (x, index[None], 2), (x, index, 1)):
                with self.assertRaises(Unsupported):
                    self.mean(values, mapping, n, self.Plan())

    def test_plan_verification_rejects_raw_map_mutation(self):
        x, index, plan = torch.ones(5, 3, 2, dtype=torch.bfloat16), torch.tensor([0, 0, 1]), self.Plan()
        with torch.no_grad():
            self.mean(x, index, 2, plan)
            self.mean(x, index, 2, plan)
            index.data[0] = 1
        with self.assertRaisesRegex(RuntimeError, "map changed"):
            plan.verify(torch.equal)

    def test_real_module_binding_request_and_restore(self):
        from opendde_kernel.integrations.stable_diffusion_aggregation import (
            install_stable_diffusion_atom_aggregation,
        )

        class TorchEncoder(torch.nn.Module):
            has_coords = True

            def __init__(self):
                super().__init__()
                self.gain = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

            def forward(self, x, index, n_token):
                return aggregate_atom_to_token(x, index, n_token, "mean") * self.gain

        class TorchDiffusion(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.atom_attention_encoder = TorchEncoder()

            def f_forward(self, x, index, n_token):
                return self.atom_attention_encoder(x, index, n_token)

        class TorchModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.diffusion_module = TorchDiffusion()

            def forward(self, x, index, n_token):
                return self.diffusion_module.f_forward(x, index, n_token)

        model = TorchModel().eval()
        parameters = [(name, id(p)) for name, p in model.named_parameters()]
        binding = install_stable_diffusion_atom_aggregation(model)
        x, index = torch.ones(5, 4, 2, dtype=torch.bfloat16), torch.tensor([0, 1, 0, 1])
        with torch.no_grad():
            value = model(x, index, 2)
            model(x, index, 2)
        self.assertEqual(value.shape, (5, 2, 2))
        self.assertTrue(torch.equal(value, torch.ones_like(value)))
        self.assertEqual(binding.completed_requests, 2)
        self.assertIsNone(binding.plan)
        self.assertEqual(parameters, [(name, id(p)) for name, p in model.named_parameters()])
        binding.restore()
        with torch.no_grad():
            self.assertEqual(model(x, index, 2).shape, x.shape)


if __name__ == "__main__":
    unittest.main()
