import hashlib
import inspect
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from opendde_kernel.integrations._capacity import v040_sample_sharding_candidate as candidate


class FakeModel:
    training = False
    def sample_diffusion(self, **kwargs):
        return kwargs


class SamplePartitionTests(unittest.TestCase):
    def test_ragged_and_empty_ranks_cover_each_sample_once(self):
        for samples in range(1, 14):
            for size in range(1, 13):
                indices = []
                for rank in range(size):
                    start, length, lengths = candidate.sample_partition(samples, size, rank)
                    self.assertEqual(sum(lengths), samples)
                    self.assertEqual(max(lengths) - min(lengths), int(samples % size != 0))
                    indices.extend(range(start, start + length))
                self.assertEqual(indices, list(range(samples)))

    def test_invalid_partition_is_rejected(self):
        for args in ((0, 3, 0), (5, 0, 0), (5, 3, -1), (5, 3, 3)):
            with self.assertRaises(ValueError):
                candidate.sample_partition(*args)

    def test_unknown_consumer_not_modified(self):
        original = FakeModel.sample_diffusion
        with self.assertRaisesRegex(ValueError, "frozen sampler"):
            candidate.install(FakeModel, None, None)
        self.assertIs(FakeModel.sample_diffusion, original)

    def test_autograd_uses_original_and_restores_exact_method(self):
        original = FakeModel.sample_diffusion
        digest = hashlib.sha256(textwrap.dedent(inspect.getsource(original)).encode()).hexdigest()
        framework = SimpleNamespace(is_grad_enabled=lambda: True)
        with patch.object(candidate, "EXPECTED", digest):
            restore = candidate.install(FakeModel, framework, None)
        try:
            self.assertEqual(FakeModel().sample_diffusion(value=17), dict(value=17))
        finally:
            restore()
        self.assertIs(FakeModel.sample_diffusion, original)
