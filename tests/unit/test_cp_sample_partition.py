import unittest
from types import SimpleNamespace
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

    def test_missing_denoiser_keyword_not_modified(self):
        class NoDenoiser:
            def sample_diffusion(self, inputs):
                return inputs

        original = NoDenoiser.sample_diffusion
        with self.assertRaisesRegex(ValueError, "denoise_net"):
            candidate.install(NoDenoiser, None, None)
        self.assertIs(NoDenoiser.sample_diffusion, original)

    def test_autograd_uses_original_and_restores_exact_method(self):
        original = FakeModel.sample_diffusion
        framework = SimpleNamespace(is_grad_enabled=lambda: True)
        restore = candidate.install(FakeModel, framework, None)
        try:
            self.assertEqual(FakeModel().sample_diffusion(value=17), dict(value=17))
        finally:
            restore()
        self.assertIs(FakeModel.sample_diffusion, original)
