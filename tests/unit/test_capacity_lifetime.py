"""Standard-library lifecycle contracts for the real capacity modules.

No Torch, OpenDDE, CUDA, network, weights, or machine-specific paths are needed.
Fake model fingerprints are scoped to installation of the test fixture only;
the production source guards are otherwise exercised unchanged.
"""

import gc
import hashlib
import inspect
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from opendde_kernel.integrations._capacity import (
    v040_cached_trunk_lifetime_candidate as trunk,
    v040_post_diffusion_features_candidate as features,
)


class FakeValue:
    is_cuda = True
    requires_grad = False
    shape = (3, 3, 4)
    dtype = "float32"

    def __init__(self, pointer=1):
        self.pointer = pointer

    def numel(self):
        return 36

    def element_size(self):
        return 4

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self.pointer)


def fake_framework():
    return SimpleNamespace(
        is_grad_enabled=lambda: False,
        cuda=SimpleNamespace(memory_allocated=lambda *args: 0),
    )


class FakeModel:
    training = False
    enable_structural_token_expansion = True
    pair_output_space = "residue"

    def run_sample_diffusion_stage(self, **kwargs):
        # Every sample must still see RelP until the original stage returns.
        return tuple(
            kwargs["input_feature_dict"]["relp"].pointer
            for _ in range(kwargs["N_sample"])
        )

    def select_pair_output_branch(self):
        return None

    def finish_predictions(self):
        return None


def fixture_fingerprints():
    return {
        name: hashlib.sha256(
            textwrap.dedent(inspect.getsource(getattr(FakeModel, name))).encode()
        ).hexdigest()
        for name in features.EXPECTED
    }


class CapacityLifetimeTests(unittest.TestCase):
    def test_public_inference_loop_without_legacy_mode(self):
        from contextlib import nullcontext
        from opendde_kernel.integrations._capacity import (
            v040_dead_trunk_features as dead,
            v040_pair_cache_rows_candidate as rows,
            v040_residue_trunk_offload as offload,
        )

        class PublicLoop(FakeModel):
            def main_inference_loop(self, input_feature_dict):
                import time
                step_st = time.time()
                pred_dict = {"start": step_st}
                pair_input_feature_dict = input_feature_dict
                s_inputs = s = z = pair_z = object()
                structural_chunk_size = 2
                input_feature_dict, s_inputs, s, z = self.expand_to_structural_tokens(
                    input_feature_dict=input_feature_dict,
                    s_inputs=s_inputs,
                    s=s,
                    z=z,
                    chunk_size=structural_chunk_size,
                )
                cache = self.prepare_diffusion_cache(
                    input_feature_dict=input_feature_dict,
                    z=z,
                )
                self.run_sample_diffusion_stage(
                    pred_dict=pred_dict,
                    cache=cache,
                )
                return pred_dict

            def expand_to_structural_tokens(self, **kwargs):
                return tuple(kwargs[k] for k in ("input_feature_dict", "s_inputs", "s", "z"))

            def prepare_diffusion_cache(self, **kwargs):
                return {"pair_z": None}

            def run_sample_diffusion_stage(self, pred_dict, cache):
                pred_dict["done"] = True

        old = PublicLoop.main_inference_loop
        digest = hashlib.sha256(textwrap.dedent(inspect.getsource(old)).encode()).hexdigest()
        with self.assertRaises(ValueError):
            trunk.install(PublicLoop, fake_framework(), self.fail)
        with patch.object(trunk, "PUBLIC_V2_EXPECTED_MAIN", digest):
            restore = trunk.install(PublicLoop, fake_framework(), self.fail)
        try:
            with patch.object(offload, "stage", return_value=None) as stage, \
                    patch.object(dead, "release") as release, \
                    patch.object(rows, "consume_structural_pair", return_value=nullcontext()) as consume:
                self.assertTrue(PublicLoop().main_inference_loop({})["done"])
                for hook in (stage, release, consume):
                    hook.assert_called_once()
                    self.assertEqual(hook.call_args.args[1], "inference")
        finally:
            restore()
        self.assertIs(PublicLoop.main_inference_loop, old)

    def install_fixture(self):
        expected = dict(features.EXPECTED)
        # This accepts only this fake class; real-consumer guards are restored
        # before execution and are never rewritten on disk or in worker code.
        with patch.dict(features.EXPECTED, fixture_fingerprints(), clear=True):
            restore = features.install(
                FakeModel, fake_framework(), lambda event: None, threshold_bytes=0
            )
        self.assertEqual(features.EXPECTED, expected)
        return restore

    def test_multisample_and_consecutive_inputs_keep_residue_features(self):
        original = FakeModel.run_sample_diffusion_stage
        restore = self.install_fixture()
        try:
            for pointer in (4, 5):
                residue = {"relp": FakeValue(pointer), "other": object()}
                structural = dict(residue)
                structural["relp"] = FakeValue(pointer + 10)
                result = FakeModel().run_sample_diffusion_stage(
                    input_feature_dict=structural,
                    cache={"pair_z": object()},
                    N_sample=3,
                )
                self.assertEqual(result, (pointer + 10,) * 3)
                self.assertNotIn("relp", structural)
                self.assertIn("relp", residue)
                self.assertIs(structural["other"], residue["other"])
        finally:
            restore()
        self.assertIs(FakeModel.run_sample_diffusion_stage, original)

    def test_sampling_exception_keeps_features_and_allows_exact_restore(self):
        original = FakeModel.run_sample_diffusion_stage
        restore = self.install_fixture()
        values = {"relp": FakeValue()}
        try:
            with self.assertRaises(KeyError):
                FakeModel().run_sample_diffusion_stage(
                    input_feature_dict=values, cache={"pair_z": object()}
                )
            self.assertIn("relp", values)
        finally:
            restore()
        self.assertIs(FakeModel.run_sample_diffusion_stage, original)

    def test_unknown_source_is_rejected_before_mutation(self):
        original = FakeModel.run_sample_diffusion_stage
        with self.assertRaises(ValueError):
            features.install(
                FakeModel, fake_framework(), lambda event: None, threshold_bytes=0
            )
        self.assertIs(FakeModel.run_sample_diffusion_stage, original)

    def test_external_tensor_alias_is_not_mutated(self):
        value = FakeValue()
        values = {"relp": value}
        reference = weakref.ref(value)
        features.release_features(
            FakeModel(), values, {"pair_z": object()},
            fake_framework(), lambda event: None, 0,
        )
        self.assertNotIn("relp", values)
        self.assertIs(reference(), value)
        self.assertEqual(value.pointer, 1)

    def test_mode_cache_and_gradient_guards_remain_enabled(self):
        guards = (
            "training", "grad", "structure", "cache", "cpu", "value_grad",
            "no_expansion",
        )
        for guard in guards:
            with self.subTest(guard=guard):
                model, framework, value = FakeModel(), fake_framework(), FakeValue()
                cache = {"pair_z": object()}
                if guard == "training":
                    model.training = True
                elif guard == "grad":
                    framework.is_grad_enabled = lambda: True
                elif guard == "structure":
                    model.pair_output_space = "structure"
                elif guard == "cache":
                    cache["pair_z"] = None
                elif guard == "cpu":
                    value.is_cuda = False
                elif guard == "value_grad":
                    value.requires_grad = True
                elif guard == "no_expansion":
                    model.enable_structural_token_expansion = False
                values = {"relp": value}
                features.release_features(
                    model, values, cache, framework,
                    lambda event: self.fail(guard), 0,
                )
                self.assertIn("relp", values)

    def test_only_the_consumed_dictionary_reference_is_released(self):
        values = {"relp": FakeValue(), "other": object()}
        reference, other = weakref.ref(values["relp"]), values["other"]
        features.release_features(
            FakeModel(), values, {"pair_z": object()},
            fake_framework(), lambda event: None, 0,
        )
        gc.collect()
        self.assertIsNone(reference())
        self.assertIs(values["other"], other)

    def test_trunk_storage_aliases_cannot_be_released(self):
        value = FakeValue(2)
        for alias in (value, FakeValue(2)):
            self.assertFalse(
                trunk.eligible(
                    FakeModel(), "inference", {"pair_z": FakeValue(3)},
                    value, alias, fake_framework(), 0,
                )
            )

    def test_trunk_mode_and_cache_guards_are_not_relaxed(self):
        self.assertTrue(
            trunk.eligible(
                FakeModel(), "inference", {"pair_z": FakeValue(3)},
                FakeValue(1), FakeValue(2), fake_framework(), 0,
            )
        )
        self.assertFalse(
            trunk.eligible(
                FakeModel(), "inference", {"pair_z": FakeValue(3)},
                FakeValue(1), FakeValue(2), fake_framework(), 8 * 1024**3,
            )
        )
        for mode in ("train", "eval", ""):
            with self.subTest(mode=mode):
                self.assertFalse(
                    trunk.eligible(
                        FakeModel(), mode, {"pair_z": FakeValue(3)},
                        FakeValue(1), FakeValue(2), fake_framework(), 0,
                    )
                )
        self.assertFalse(
            trunk.eligible(
                FakeModel(), "inference", {}, FakeValue(1), FakeValue(2),
                fake_framework(), 0,
            )
        )


if __name__ == "__main__":
    unittest.main()
