import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from opendde_kernel.integrations import opendde_stage2_pairformer as bridge


def aggregate_atom_to_token(x, ids, n_token=None, reduce="mean"):
    return "original"


class AtomAttentionEncoder:
    training = False
    def forward(self, x, ids):
        return aggregate_atom_to_token(x, ids, 5, "mean")


class Model:
    training = False
    def __init__(self):
        self.input_embedder = SimpleNamespace(atom_attention_encoder=AtomAttentionEncoder())
    def forward(self):
        return None


class InputMeanBindingTests(unittest.TestCase):
    def test_instance_scope_dispatch_fallback_and_restore(self):
        model, untouched = Model(), Model()
        encoder = model.input_embedder.atom_attention_encoder
        original = encoder.forward
        calls = []
        output = SimpleNamespace(shape=(5, 384), dtype="bf16")
        class Ordered:
            calls = 0
            table_builds = 0
            def __call__(self, *args):
                calls.append(args)
                self.calls += 1
                return output
        framework = SimpleNamespace(is_grad_enabled=lambda: False,
            bfloat16="bf16", int32="i32", int64="i64")
        x = SimpleNamespace(is_cuda=True, dtype="bf16", ndim=2, device="cuda", shape=(7, 384))
        ids = SimpleNamespace(ndim=1, device="cuda", dtype="i64", numel=lambda: 7)
        adapter = bridge.OpenDDEStage2PairformerAdapter()
        with patch.dict(os.environ, {"LIFERNEL_CP_INPUT_SOURCE_MEAN": "1",
                                     "LIFERNEL_CP_REPLICATED_INPUT_OWNER": "0"}):
            with patch.dict(sys.modules, {"torch": framework,
                "opendde_kernel.ops.source_ordered_mean": SimpleNamespace(SourceOrderedMean=Ordered)}):
                adapter._patch_model_inference_route(model, None)
                try:
                    self.assertIs(encoder.forward(x, ids), output)
                    self.assertEqual(untouched.input_embedder.atom_attention_encoder.forward(x, ids), "original")
                    encoder.training = True
                    self.assertEqual(encoder.forward(x, ids), "original")
                finally:
                    adapter.restore()
        self.assertEqual(calls, [(x, ids, 5, "mean")])
        self.assertEqual(encoder.forward, original)
