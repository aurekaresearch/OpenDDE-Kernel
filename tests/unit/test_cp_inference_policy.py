import os
import unittest
from unittest.mock import patch
from opendde_kernel.integrations.cp_inference_policy import resolve, candidate_context, DEFAULTS


class CPInferencePolicyTests(unittest.TestCase):
    def env(self, cp):
        return dict(LIFERNEL_CP_INFERENCE_PROFILE="portable-v1",
                    LIFERNEL_INFERENCE_BACKEND="opendde_kernel", LIFERNEL_CP_SIZE=str(cp))

    def test_baseline_untouched_and_arbitrary_positive_groups(self):
        self.assertIsNone(resolve({}))
        for cp in (1, 2, 3, 4, 5, 8, 13):
            size, values = resolve(self.env(cp))
            self.assertEqual(size, cp)
            self.assertEqual(values, {} if cp == 1 else DEFAULTS)

    def test_invalid_or_conflicting_modes_decline_before_mutation(self):
        cases = [dict(self.env(0)), dict(self.env(-2)),
                 dict(self.env(2), LIFERNEL_INFERENCE_BACKEND="torch"),
                 dict(self.env(2), LIFERNEL_FP8="1"),
                 dict(self.env(2), WORLD_SIZE="4"),
                 dict(self.env(2), LIFERNEL_NUMERICAL_MODE="fast"),
                 dict(self.env(2), LIFERNEL_CP_INPUT_SOURCE_MEAN="0")]
        for env in cases:
            with self.assertRaises(ValueError):
                resolve(env)

    def test_environment_restores_even_on_failure(self):
        env = self.env(3)
        with patch.dict(os.environ, env, clear=True):
            before = dict(os.environ)
            with self.assertRaisesRegex(RuntimeError, "original"):
                with candidate_context():
                    self.assertEqual(os.environ["LIFERNEL_CP_SAMPLE_SHARD"], "1")
                    raise RuntimeError("original")
            self.assertEqual(dict(os.environ), before)

    def test_no_portable_profile_installs_members_for_cp1(self):
        env = dict(self.env(1), LIFERNEL_CP_INFERENCE_PROFILE="portable-v2")
        for profile in ("portable-v1", "portable-v2", "portable-v3"):
            self.assertEqual(resolve(dict(env,LIFERNEL_CP_INFERENCE_PROFILE=profile)), (1, {}))
        with patch.dict(os.environ, env, clear=True):
            with candidate_context():
                self.assertNotIn("LIFERNEL_CP_INPUT_SOURCE_MEAN", os.environ)
                self.assertNotIn("LIFERNEL_CP_DIFFUSION_MEMBER", os.environ)
                self.assertNotIn("LIFERNEL_CP_SAMPLE_SHARD", os.environ)
            self.assertNotIn("LIFERNEL_CP_INPUT_SOURCE_MEAN", os.environ)
        for cp in (2,3,4,8,13):
            self.assertEqual(resolve(dict(self.env(cp), LIFERNEL_CP_INFERENCE_PROFILE="portable-v2")),
                             (cp, DEFAULTS))

    def test_v2_rejects_cp1_conflicting_ownership(self):
        env = dict(self.env(1), LIFERNEL_CP_INFERENCE_PROFILE="portable-v2")
        for key,value in (("LIFERNEL_CP_INPUT_SOURCE_MEAN","1"),("LIFERNEL_CP_DIFFUSION_MEMBER","bioir"),
                          ("LIFERNEL_CP_SAMPLE_SHARD","1")):
            with self.assertRaises(ValueError):
                resolve(dict(env, **{key:value}))

    def test_v3_changes_only_the_diffusion_member(self):
        for cp in (2,3,4,8,13):
            v2 = dict(self.env(cp), LIFERNEL_CP_INFERENCE_PROFILE="portable-v2")
            v3 = dict(v2, LIFERNEL_CP_INFERENCE_PROFILE="portable-v3")
            expected = dict(resolve(v2)[1], LIFERNEL_CP_DIFFUSION_MEMBER="bioir")
            self.assertEqual(resolve(v3), (cp, expected))
            with self.assertRaises(ValueError):
                resolve(dict(v3, LIFERNEL_CP_DIFFUSION_MEMBER="own"))
