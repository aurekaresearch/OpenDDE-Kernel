"""Host control-flow equivalence only; no Torch/GPU performance claim."""
import unittest
from types import SimpleNamespace

from test_diffusion_cache_identity_contract import Tensor, block, load


# Frozen Python traversal from 24413a1, kept as an independent negative/control
# implementation so these contracts also run in a source export without Git.
def previous_signature(layer, namespace):
    sig = []
    paths = namespace["_TOKEN_BLOCK_PARAMS"]
    if getattr(layer.attention_pair_bias, "cross_attention_mode", False):
        paths += ("attention_pair_bias.layernorm_kv.linear_s", "attention_pair_bias.layernorm_kv.linear_nobias_s")
    for path in paths:
        module = layer
        for part in path.split("."):
            module = getattr(module, part)
        for value in (module.weight, getattr(module, "bias", None)):
            if value is not None:
                sig.append(namespace["_tensor_cache_signature"](value))
    paths = namespace["_TOKEN_BLOCK_NORMS"]
    if getattr(layer.attention_pair_bias, "cross_attention_mode", False):
        paths += ("attention_pair_bias.layernorm_kv.layernorm_a", "attention_pair_bias.layernorm_kv.layernorm_s")
    norms = []
    for path in paths:
        module = layer
        for part in path.split("."):
            module = getattr(module, part)
        norms.append(namespace["_normalization_cache_signature"](module))
    attention = layer.attention_pair_bias.attention
    return (bool(getattr(layer.attention_pair_bias, "cross_attention_mode", False)), attention.num_heads,
            attention.c_hidden, tuple(sig), tuple(norms))


def cross_block(namespace):
    layer = block(namespace)
    layer.attention_pair_bias.cross_attention_mode = True
    layer.attention_pair_bias.layernorm_kv = SimpleNamespace(
        linear_s=SimpleNamespace(weight=Tensor(), bias=Tensor()),
        linear_nobias_s=SimpleNamespace(weight=Tensor(), bias=None),
        layernorm_a=SimpleNamespace(weight=Tensor(), bias=None, eps=1e-5),
        layernorm_s=SimpleNamespace(weight=Tensor(), bias=Tensor(), eps=1e-5))
    return layer


class TrackingProxy:
    def __init__(self, value, trace, prefix="block"):
        self._value, self._trace, self._prefix = value, trace, prefix

    def __getattr__(self, name):
        path = self._prefix + "." + name
        self._trace.append(path)
        value = getattr(self._value, name)
        return TrackingProxy(value, self._trace, path) if isinstance(value, SimpleNamespace) else value


class SignatureHostContract(unittest.TestCase):
    def native_fixture(self, namespace, cross=False):
        # Real extraction of the fast function, with dependency-free stand-ins
        # for the five exact consumer class identities. Actual Torch CPU is a
        # separate owner gate; these objects make no tensor-runtime claim.
        names = ("DiffusionTransformerBlock", "AttentionPairBias", "ConditionedTransitionBlock", "Attention", "AdaptiveLayerNorm")
        classes = tuple(type(name, (SimpleNamespace,), {"__module__": "opendde.model.modules.transformer"}) for name in names)
        namespace["_signature_native_types"] = lambda: classes
        raw = cross_block(namespace) if cross else block(namespace)
        apb, ctb = raw.attention_pair_bias, raw.conditioned_transition_block
        apb.attention = classes[3](**vars(apb.attention))
        apb.layernorm_a = classes[4](**vars(apb.layernorm_a))
        ctb.adaln = classes[4](**vars(ctb.adaln))
        if cross:
            apb.layernorm_kv = classes[4](**vars(apb.layernorm_kv))
        raw.attention_pair_bias = classes[1](**vars(apb))
        raw.conditioned_transition_block = classes[2](**vars(ctb))
        return classes[0](**vars(raw)), classes

    def test_exact_class_local_binding_matches_all_previous_metadata(self):
        namespace = load()
        for cross in (False, True):
            layer, _ = self.native_fixture(namespace, cross)
            self.assertIsNotNone(namespace["_block_signature_modules"](layer))
            self.assertEqual(namespace["_block_param_signature"](layer), previous_signature(layer, namespace))
            for field, value in (("pointer", 200), ("device", "cuda:1"), ("dtype", "fp32"),
                                 ("shape", (1, 4)), ("strides", (1, 2)), ("offset", 1), ("_version", 1)):
                tensor = layer.attention_pair_bias.attention.linear_q.weight
                before = namespace["_block_param_signature"](layer)
                setattr(tensor, field, value)
                after = namespace["_block_param_signature"](layer)
                self.assertNotEqual(before, after)
                self.assertEqual(after, previous_signature(layer, namespace))

    def test_exact_class_parent_and_parameter_replacement_is_observed(self):
        namespace = load()
        layer, classes = self.native_fixture(namespace, True)
        before = namespace["_block_param_signature"](layer)
        layer.attention_pair_bias.attention.linear_q.weight = Tensor()
        self.assertNotEqual(namespace["_block_param_signature"](layer), before)
        replacement, _ = self.native_fixture(namespace, True)
        # Keep this test's original exact class tuple while replacing parents.
        namespace["_signature_native_types"] = lambda: classes
        layer.attention_pair_bias = classes[1](**vars(replacement.attention_pair_bias))
        layer.attention_pair_bias.attention = classes[3](**vars(replacement.attention_pair_bias.attention))
        layer.attention_pair_bias.layernorm_a = classes[4](**vars(replacement.attention_pair_bias.layernorm_a))
        layer.attention_pair_bias.layernorm_kv = classes[4](**vars(replacement.attention_pair_bias.layernorm_kv))
        self.assertIsNotNone(namespace["_block_signature_modules"](layer))
        self.assertEqual(namespace["_block_param_signature"](layer), previous_signature(layer, namespace))
        self.assertNotEqual(namespace["_block_param_signature"](layer), before)

    def test_custom_parent_and_subclass_retain_generic_fallback(self):
        namespace = load()
        layer, classes = self.native_fixture(namespace)
        layer.attention_pair_bias = SimpleNamespace(**vars(layer.attention_pair_bias))
        self.assertIsNone(namespace["_block_signature_modules"](layer))
        self.assertEqual(namespace["_block_param_signature"](layer), previous_signature(layer, namespace))
        subclass = type("Derived", (classes[0],), {})
        layer = subclass(**vars(layer))
        self.assertIsNone(namespace["_block_signature_modules"](layer))
        self.assertEqual(namespace["_block_param_signature"](layer), previous_signature(layer, namespace))

    def test_exact_same_key_for_self_cross_and_omitted_cross_flag(self):
        namespace = load()
        for layer in (block(namespace), cross_block(namespace)):
            with self.subTest(cross=layer.attention_pair_bias.cross_attention_mode):
                self.assertEqual(previous_signature(layer, namespace), namespace["_block_param_signature"](layer))
        del layer.attention_pair_bias.cross_attention_mode
        self.assertEqual(previous_signature(layer, namespace), namespace["_block_param_signature"](layer))

    def test_custom_attribute_access_order_and_exception_are_unchanged(self):
        namespace = load()
        layer, trace = cross_block(namespace), []
        proxy = TrackingProxy(layer, trace)
        previous = previous_signature(proxy, namespace)
        expected_trace = trace[:]
        trace.clear()
        self.assertEqual(namespace["_block_param_signature"](proxy), previous)
        self.assertEqual(trace, expected_trace)
        del layer.attention_pair_bias.attention.linear_v
        trace.clear()
        with self.assertRaises(AttributeError) as original_error:
            previous_signature(proxy, namespace)
        expected_trace = trace[:]
        trace.clear()
        with self.assertRaises(AttributeError) as new_error:
            namespace["_block_param_signature"](proxy)
        self.assertEqual(str(new_error.exception), str(original_error.exception))
        self.assertEqual(trace, expected_trace)

    def test_compiled_getters_never_hold_resolved_module_references(self):
        namespace = load()
        layer = block(namespace)
        before = namespace["_block_param_signature"](layer)
        layer.attention_pair_bias.attention.linear_q = SimpleNamespace(weight=Tensor(), bias=None)
        after = namespace["_block_param_signature"](layer)
        self.assertNotEqual(after, before)
        self.assertEqual(after, previous_signature(layer, namespace))
        layer.attention_pair_bias = cross_block(namespace).attention_pair_bias
        after = namespace["_block_param_signature"](layer)
        self.assertEqual(after, previous_signature(layer, namespace))

    def test_all_metadata_fields_still_invalidate_and_match_previous_key(self):
        namespace = load()
        for name, replacement in (("pointer", 200), ("device", "cuda:1"), ("dtype", "fp32"),
                                  ("shape", (1, 4)), ("strides", (1, 2)), ("offset", 1), ("_version", 1)):
            with self.subTest(field=name):
                layer = block(namespace)
                before = namespace["_block_param_signature"](layer)
                setattr(layer.attention_pair_bias.attention.linear_q.weight, name, replacement)
                after = namespace["_block_param_signature"](layer)
                self.assertNotEqual(after, before)
                self.assertEqual(after, previous_signature(layer, namespace))

    def test_fixed_signature_remains_equal_and_hashable_for_200_calls(self):
        namespace = load()
        native, _ = self.native_fixture(namespace, True)
        for layer in (block(namespace), cross_block(namespace), native):
            key = namespace["_block_param_signature"](layer)
            stored = {key: object()}
            for _ in range(200):
                new_key = namespace["_block_param_signature"](layer)
                self.assertEqual(new_key, key)
                self.assertIs(stored[new_key], stored[key])


if __name__ == "__main__":
    unittest.main()
