import unittest


class ChannelMajorLayerNormFallbackTest(unittest.TestCase):
    def test_cpu_fallback_matches_torch(self):
        import torch

        from opendde_kernel.ops.channel_major_layer_norm import (
            channel_major_layer_norm,
        )

        torch.manual_seed(7)
        source = torch.randn(1, 3, 5, 8)
        weight = torch.randn(8)
        bias = torch.randn(8)
        expected = torch.nn.functional.layer_norm(
            source, (8,), weight, bias, 1e-5
        )
        actual = channel_major_layer_norm(
            source, weight, bias, 1e-5
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_instance_installer_restores_original_forward(self):
        import torch

        from opendde_kernel.ops.channel_major_layer_norm import (
            install_channel_major_layer_norms,
            restore_channel_major_layer_norms,
        )

        module = torch.nn.LayerNorm(8)
        model = torch.nn.Sequential(module)
        source = torch.randn(2, 3, 8)
        expected = model(source)
        self.assertNotIn("forward", module.__dict__)
        patched = install_channel_major_layer_norms(model)
        self.assertEqual(len(patched), 1)
        self.assertTrue(torch.equal(model(source), expected))
        restore_channel_major_layer_norms(patched)
        self.assertNotIn("forward", module.__dict__)
        self.assertTrue(torch.equal(model(source), expected))


if __name__ == "__main__":
    unittest.main()
