"""Dependency-free replay control flow; no CUDA execution is claimed."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).parents[2] / "src/opendde_kernel/integrations/opendde_diffusion_fusion.py"

# Exact function text from kernel 969c0457622546338dfb95d9c8ee184b95aeb731,
# src/opendde_kernel/integrations/opendde_diffusion_fusion.py:114-118.
# Preserve the negative control in exported source without requiring .git.
BASELINE_GRAPH_KEY_SOURCE = '''def _graph_key(*tensors: Any) -> tuple:
    import torch

    return tuple((tuple(t.shape), t.dtype) for t in tensors) + (
        bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None)
'''
BASELINE_GRAPH_KEY_SHA256 = "e0d3a666ac1f07a1d6ecc0e0732d99c5cf445369fd63e36f5f153ca930ea79e0"


def load_functions(source=None):
    tree = ast.parse(SOURCE.read_text() if source is None else source)
    names = {"_GraphRunner", "_graph_key", "_run_graphed"}
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
    namespace = {"_graphs_enabled": lambda: True}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace


class Tensor:
    is_cuda = True

    def __init__(self, device, values=(1, 2), stride=(1,)):
        self.shape, self.dtype, self.device = (2,), "bf16", device
        self.values, self._stride = tuple(values), stride

    def copy_(self, src):
        # Logical-value copy into the capture's fixed storage; a CUDA cross-
        # device copy is possible, so replay cannot rely on copy_ to reject it.
        self.values = src.values

    def clone(self):
        return Tensor(self.device, self.values)

    def stride(self):
        return self._stride


class GraphDeviceContract(unittest.TestCase):
    def setUp(self):
        torch = ModuleType("torch")
        torch.is_autocast_enabled = lambda *_: False
        torch.get_autocast_dtype = lambda *_: "bf16"
        ops = ModuleType("opendde_kernel.ops")
        ops.diffusion_block_elementwise = SimpleNamespace(enabled=lambda: True)
        self.patch = patch.dict("sys.modules", {"torch": torch, "opendde_kernel.ops": ops})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def runner(self, namespace):
        runner = object.__new__(namespace["_GraphRunner"])
        runner.static_in = (Tensor("cuda:0"),)
        runner.static_out = Tensor("cuda:0")
        runner.graph = SimpleNamespace(replay=lambda: setattr(runner.static_out, "values", runner.static_in[0].values))
        return runner

    def test_each_input_device_participates_in_key(self):
        key = load_functions()["_graph_key"]
        self.assertNotEqual(key(Tensor("cuda:0")), key(Tensor("cuda:1")))
        self.assertNotEqual(key(Tensor("cuda:0"), Tensor("cuda:0")),
                            key(Tensor("cuda:0"), Tensor("cuda:1")))

    def test_wrong_device_cannot_hit_existing_graph(self):
        namespace = load_functions()
        key, run = namespace["_graph_key"], namespace["_run_graphed"]
        graphs = {key(Tensor("cuda:0")): self.runner(namespace)}
        status = SimpleNamespace(eager_calls=0, graph_replays=0)
        calls = []

        def same_device_forward(value):
            calls.append(value.device)
            raise RuntimeError("input and weights must be on the same device")

        with self.assertRaisesRegex(RuntimeError, "same device"):
            run(graphs, status, key(Tensor("cuda:1")), same_device_forward, (Tensor("cuda:1"),))
        self.assertEqual(calls, ["cuda:1"])
        self.assertEqual((status.eager_calls, status.graph_replays), (1, 0))

    def test_baseline_negative_control_replays_old_device_without_forward(self):
        self.assertEqual(hashlib.sha256(BASELINE_GRAPH_KEY_SOURCE.encode()).hexdigest(), BASELINE_GRAPH_KEY_SHA256)
        namespace = load_functions()
        exec(compile("from __future__ import annotations\n" + BASELINE_GRAPH_KEY_SOURCE,
                     "969c045-frozen-graph-key", "exec"), namespace)
        key, run = namespace["_graph_key"], namespace["_run_graphed"]
        self.assertEqual(key(Tensor("cuda:0")), key(Tensor("cuda:1")))
        graphs = {key(Tensor("cuda:0")): self.runner(namespace)}
        status = SimpleNamespace(eager_calls=0, graph_replays=0)
        calls = []
        output = run(graphs, status, key(Tensor("cuda:1")), lambda value: calls.append(value), (Tensor("cuda:1", (8, 9)),))
        self.assertEqual(output.device, "cuda:0")
        self.assertEqual(output.values, (8, 9))
        self.assertEqual(calls, [])
        self.assertEqual(status.graph_replays, 1)

    def test_stride_is_not_a_key_and_replay_copies_logical_values(self):
        namespace = load_functions()
        contiguous = Tensor("cuda:0", (8, 9), stride=(1,))
        strided = Tensor("cuda:0", (8, 9), stride=(2,))
        self.assertEqual(namespace["_graph_key"](contiguous), namespace["_graph_key"](strided))
        runner = self.runner(namespace)
        self.assertEqual(runner(strided).values, (8, 9))


if __name__ == "__main__":
    unittest.main()
