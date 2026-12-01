"""No-GPU ownership and ordering tests for the opt-in CP lifetime change."""
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from opendde_kernel.integrations._capacity.v040_post_diffusion_features_candidate import release_sampling_caches


class SamplingCacheReleaseTests(TestCase):
    def fixture(self, training=False, grad=False):
        calls = []
        model = SimpleNamespace(training=training,
            _lifernel_diffusion_release_caches_v1=lambda: calls.append("release"))
        framework = SimpleNamespace(is_grad_enabled=lambda: grad,
            cuda=SimpleNamespace(synchronize=lambda: calls.append("sync"),
                                 memory_allocated=lambda: 123))
        return model, framework, calls

    def test_disabled_is_noop(self):
        m, t, calls = self.fixture()
        with patch.dict(os.environ, {"LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "0"}):
            release_sampling_caches(m, t, calls.append)
        self.assertEqual(calls, [])

    def test_training_and_autograd_are_untouched(self):
        for training, grad in ((True, False), (False, True)):
            m, t, calls = self.fixture(training, grad)
            with patch.dict(os.environ, {"LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "1"}):
                release_sampling_caches(m, t, calls.append)
            self.assertEqual(calls, [])

    def test_release_order_and_receipt(self):
        m, t, calls = self.fixture()
        with patch.dict(os.environ, {"LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "1"}):
            release_sampling_caches(m, t, calls.append)
        self.assertEqual(calls[:2], ["sync", "release"])
        self.assertEqual(calls[2]["phase"], "sampling_caches_released")

    def test_missing_owned_cache_is_rejected(self):
        m, t, calls = self.fixture()
        del m._lifernel_diffusion_release_caches_v1
        with patch.dict(os.environ, {"LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "1"}):
            with self.assertRaisesRegex(RuntimeError, "owned fusion cache"):
                release_sampling_caches(m, t, calls.append)
        self.assertEqual(calls, [])

    def test_accelerated_member_rollout_is_released_before_measurement(self):
        m, t, calls = self.fixture()
        m._lifernel_cp_diffusion_member_v1 = SimpleNamespace(
            release_rollout=lambda: calls.append("bioir_release"))
        with patch.dict(os.environ, {"LIFERNEL_CP_RELEASE_AFTER_SAMPLING": "1"}):
            release_sampling_caches(m, t, calls.append)
        self.assertEqual(calls[:3], ["sync", "release", "bioir_release"])
