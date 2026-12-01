import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opendde_kernel.integrations import opendde_stage2_pairformer as bridge
from opendde_kernel.integrations.input_source_mean import InputSourceMeanBinding


def aggregate_atom_to_token(x_atom, atom_to_token_idx, n_token=None, reduce="mean"):
    return "original"


class AtomAttentionEncoder:
    training = False
    def forward(self, x, ids):
        return aggregate_atom_to_token(x_atom=x, atom_to_token_idx=ids)


class Model:
    training = False
    def __init__(self):
        self.input_embedder = SimpleNamespace(atom_attention_encoder=AtomAttentionEncoder())
    def forward(self):
        return None


class SharedInputMeanTests(unittest.TestCase):
    def setUp(self):
        self.framework = SimpleNamespace(is_grad_enabled=lambda: False,
            bfloat16="bf16", int32="i32", int64="i64")
        self.x = SimpleNamespace(is_cuda=True, dtype="bf16", ndim=2, device="cuda", shape=(7,384))
        self.ids = SimpleNamespace(ndim=1, dtype="i64", device="cuda", numel=lambda: 7)
        output = SimpleNamespace(shape=(5,384), dtype="bf16")
        class Ordered:
            table_builds = 1
            def __call__(self, *args):
                return output
        self.factory, self.output = Ordered, output

    def test_local_prepare_installs_same_member_and_restores_after_local_adapter(self):
        model, calls = Model(), []
        original = model.input_embedder.atom_attention_encoder.forward
        local = SimpleNamespace(prepare=lambda m,p: calls.append("prepare") or m,
                                restore=lambda: calls.append("restore"))
        adapter = bridge.OpenDDEStage2PairformerAdapter()
        fake_flash = SimpleNamespace(flashpairformer_requested=lambda: False,
                                     preload_flashpairformer_attention=lambda: None)
        fake_mean = SimpleNamespace(SourceOrderedMean=self.factory, triton=True)
        with patch.dict(os.environ, {"LIFERNEL_CP_INPUT_SOURCE_MEAN":"1"}):
            with patch.dict(sys.modules, {"torch": self.framework,
                "opendde_kernel.ops.flashpairformer_attention":fake_flash,
                "opendde_kernel.ops.source_ordered_mean":fake_mean}):
                with patch.object(adapter, "can_handle", return_value=True), \
                     patch.object(bridge.OpenDDENoCPLocalAdapter, "create", return_value=local):
                    self.assertIs(adapter.prepare(model, SimpleNamespace(mode=bridge.ParallelMode.SINGLE)), model)
                    self.assertIs(model.input_embedder.atom_attention_encoder.forward(self.x,self.ids), self.output)
                    self.assertEqual(adapter._input_mean_binding.report()["calls"], 1)
                    adapter.restore()
        self.assertEqual(calls, ["prepare","restore"])
        self.assertEqual(model.input_embedder.atom_attention_encoder.forward, original)

    def test_default_off_does_not_install(self):
        adapter = bridge.OpenDDEStage2PairformerAdapter()
        with patch.dict(os.environ, {"LIFERNEL_CP_INPUT_SOURCE_MEAN":"0"}):
            adapter._install_input_mean_binding(Model())
        self.assertIsNone(adapter._input_mean_binding)

    def test_unsupported_and_training_keep_original_with_telemetry(self):
        model = Model()
        binding = InputSourceMeanBinding(model, self.framework, self.factory)
        self.x.dtype = "fp32"
        self.assertEqual(model.input_embedder.atom_attention_encoder.forward(self.x,self.ids), "original")
        model.training = True
        self.assertEqual(model.input_embedder.atom_attention_encoder.forward(self.x,self.ids), "original")
        self.assertEqual(binding.report()["fallbacks"], 1)
        self.assertEqual(binding.report()["skipped_grad_calls"], 1)
        binding.restore()

    def test_missing_triton_retains_correctness_fallback(self):
        fake = SimpleNamespace(SourceOrderedMean=self.factory, triton=None)
        model = Model()
        with patch.dict(sys.modules, {"opendde_kernel.ops.source_ordered_mean":fake}):
            binding = InputSourceMeanBinding(model, self.framework)
            self.assertEqual(model.input_embedder.atom_attention_encoder.forward(self.x,self.ids), "original")
            self.assertEqual(binding.report()["fallbacks"], 1)
            binding.restore()

    def test_instance_isolation_and_restore_ownership(self):
        model, untouched = Model(), Model()
        binding = InputSourceMeanBinding(model, self.framework, self.factory)
        self.assertEqual(untouched.input_embedder.atom_attention_encoder.forward(self.x,self.ids), "original")
        model.input_embedder.atom_attention_encoder.forward = lambda *args: None
        with self.assertRaisesRegex(RuntimeError, "ownership changed"):
            binding.restore()
