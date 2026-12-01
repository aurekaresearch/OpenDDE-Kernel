"""Dependency-free actual-function metadata contracts; no Torch/GPU claim."""
import ast
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).parents[2] / "src/opendde_kernel/integrations/opendde_diffusion_fusion.py"


def load():
    tree = ast.parse(SOURCE.read_text())
    names = {"_tensor_cache_signature", "_normalization_cache_signature", "_PairEpoch",
             "_block_param_signature", "_block_signature_modules", "_block_graph_signature", "_weights_signature", "_graph_weights_epoch", "_token_block_weights"}
    constants = {"_NATIVE_METADATA_TYPES", "_TOKEN_BLOCK_PARAMS", "_TOKEN_BLOCK_NORMS", "_TOKEN_BLOCK_PARAM_GETTERS",
                 "_TOKEN_BLOCK_CROSS_PARAM_GETTERS", "_TOKEN_BLOCK_NORM_GETTERS", "_TOKEN_BLOCK_CROSS_NORM_GETTERS"}
    body = [n for n in tree.body if
            isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
            or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *body], type_ignores=[])
    namespace = {"attrgetter": attrgetter}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace


class Tensor:
    def __init__(self, pointer=100, device="cuda:0", dtype="bf16", shape=(2, 2), stride=(2, 1), offset=0):
        self.pointer, self.device, self.dtype = pointer, device, dtype
        self.shape, self.strides, self.offset, self._version = shape, stride, offset, 0

    def data_ptr(self): return self.pointer
    def stride(self): return self.strides
    def storage_offset(self): return self.offset


def block(namespace):
    value = SimpleNamespace()
    for path in namespace["_TOKEN_BLOCK_PARAMS"]:
        owner = value
        for part in path.split("."):
            if not hasattr(owner, part): setattr(owner, part, SimpleNamespace())
            owner = getattr(owner, part)
        owner.weight, owner.bias = Tensor(), None
    for path in namespace["_TOKEN_BLOCK_NORMS"]:
        owner = value
        for part in path.split("."):
            if not hasattr(owner, part): setattr(owner, part, SimpleNamespace())
            owner = getattr(owner, part)
        owner.weight, owner.bias, owner.eps = Tensor(), None, 1e-5
    apb = value.attention_pair_bias
    apb.cross_attention_mode = False
    apb.attention.num_heads, apb.attention.c_hidden = 2, 4
    apb.linear_nobias_z = SimpleNamespace(weight=Tensor(), bias=None)
    apb.layernorm_z = SimpleNamespace(weight=Tensor(), bias=None, eps=1e-5)
    value.residual_path = SimpleNamespace(training=False)
    return value


class CacheIdentityContract(unittest.TestCase):
    def test_pair_epoch_changes_for_same_object_storage_or_metadata_rebind(self):
        namespace = load()
        for name, replacement in (("pointer", 200), ("device", "cuda:1"), ("dtype", "fp32"),
                                  ("shape", (1, 4)), ("strides", (1, 2)), ("offset", 1)):
            with self.subTest(field=name):
                pair, epoch = Tensor(), namespace["_PairEpoch"]()
                epoch.observe(pair)
                before, old_key = epoch.epoch, (id(pair), pair._version)
                setattr(pair, name, replacement)
                self.assertEqual((id(pair), pair._version), old_key)  # preserved baseline collision
                epoch.observe(pair)
                self.assertGreater(epoch.epoch, before)

    def test_fixed_pair_and_block_signatures_stable_for_200_calls(self):
        namespace = load()
        pair, epoch, layer = Tensor(), namespace["_PairEpoch"](), block(namespace)
        epoch.observe(pair)
        expected_epoch = epoch.epoch
        expected = namespace["_block_graph_signature"](layer, fusable=True)
        for _ in range(200):
            epoch.observe(pair)
            self.assertEqual(epoch.epoch, expected_epoch)
            self.assertEqual(namespace["_block_graph_signature"](layer, fusable=True), expected)

    def test_omitted_cross_flag_retains_the_existing_false_default(self):
        namespace = load()
        layer = block(namespace)
        original = namespace["_block_param_signature"](layer)
        del layer.attention_pair_bias.cross_attention_mode
        self.assertEqual(namespace["_block_param_signature"](layer), original)

    def test_parameter_replacement_same_pointer_and_version_is_not_same_key(self):
        namespace = load()
        layer = block(namespace)
        before = namespace["_block_param_signature"](layer)
        old = layer.attention_pair_bias.attention.linear_q.weight
        new = Tensor(pointer=old.pointer)
        self.assertEqual((old.data_ptr(), old._version), (new.data_ptr(), new._version))
        layer.attention_pair_bias.attention.linear_q.weight = new
        self.assertNotEqual(namespace["_block_param_signature"](layer), before)

    def test_token_graph_key_includes_projection_parameters_not_only_pair_bias(self):
        namespace = load()
        layer = block(namespace)
        module = SimpleNamespace(blocks=[layer])
        old_bias_key = namespace["_weights_signature"](module)
        old_graph_key = namespace["_block_graph_signature"](layer, fusable=True)
        layer.attention_pair_bias.attention.linear_q.weight._version += 1
        self.assertEqual(namespace["_weights_signature"](module), old_bias_key)
        self.assertNotEqual(namespace["_block_graph_signature"](layer, fusable=True), old_graph_key)
        tree = ast.parse(SOURCE.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_run_graphed"]
        token_call = next(n for n in calls if "'token'" in ast.unparse(n.args[2]))
        self.assertIn("block_signature", ast.unparse(token_call.args[2]))

    def test_norm_affine_version_and_epsilon_participate(self):
        namespace = load()
        norm = SimpleNamespace(weight=Tensor(), bias=Tensor(), eps=1e-5)
        before = namespace["_normalization_cache_signature"](norm)
        norm.weight._version += 1
        self.assertNotEqual(namespace["_normalization_cache_signature"](norm), before)
        before = namespace["_normalization_cache_signature"](norm)
        norm.eps = 1e-3
        self.assertNotEqual(namespace["_normalization_cache_signature"](norm), before)

    def test_fixed_graph_signature_retains_capture_but_parameter_change_drops_it(self):
        namespace = load()
        layer = block(namespace)
        signature = namespace["_block_graph_signature"](layer, fusable=True)
        runner = object()
        other_shape = object()
        graphs = {("capture",): runner, ("other_shape",): other_shape}
        for _ in range(200):
            namespace["_graph_weights_epoch"](graphs, signature)
            self.assertIs(graphs[("capture",)], runner)
            self.assertIs(graphs[("other_shape",)], other_shape)
        graphs["disabled"] = True
        layer.attention_pair_bias.attention.linear_q.weight._version += 1
        changed = namespace["_block_graph_signature"](layer, fusable=True)
        namespace["_graph_weights_epoch"](graphs, changed)
        self.assertNotIn(("capture",), graphs)
        self.assertTrue(graphs["disabled"])
        self.assertEqual(graphs["_block_signature"], changed)

    def test_parameter_change_rebuilds_actual_weight_cache_after_graph_clear(self):
        namespace = load()
        layer, builds = block(namespace), []

        def construct(value, dtype):
            result = SimpleNamespace(dtype=dtype, signature=namespace["_block_param_signature"](value))
            builds.append(result)
            return result

        namespace["_TokenBlockWeights"] = construct
        old = namespace["_token_block_weights"](layer, "bf16")
        old_sig = namespace["_block_graph_signature"](layer, fusable=True)
        graphs = {("capture",): object()}
        namespace["_graph_weights_epoch"](graphs, (old_sig,))
        layer.attention_pair_bias.attention.linear_q.weight._version += 1
        new_sig = namespace["_block_graph_signature"](layer, fusable=True)
        namespace["_graph_weights_epoch"](graphs, (new_sig,))
        new = namespace["_token_block_weights"](layer, "bf16")
        self.assertNotIn(("capture",), graphs)
        self.assertIsNot(old, new)
        self.assertEqual(len(builds), 2)


if __name__ == "__main__":
    unittest.main()
