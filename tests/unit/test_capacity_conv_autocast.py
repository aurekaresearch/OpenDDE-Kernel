"""Dependency-free tests of the installed capacity convolution dispatch code.

These test the actual production module, without rewriting its source. Only
the synthetic model's expected fingerprint is patched within fixture setup.
No Torch, CUDA, model checkout, or machine-specific path is required.
"""

import hashlib
import inspect
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opendde_kernel.integrations._capacity import (
    v040_diffusion_conv_rows_candidate as conv,
)


F = SimpleNamespace(conv2d=lambda *args: "original-convolution")


class FakeAttention:
    training = False

    def standard_multihead_attention(self, z, weight):
        if True:
            bias = F.conv2d(z, weight)
        return bias


def fake_framework(autocast):
    return SimpleNamespace(
        is_grad_enabled=lambda: False,
        is_autocast_enabled=lambda: autocast,
        float32="float32",
        cuda=SimpleNamespace(memory_allocated=lambda *args: 0),
    )


def fake_values():
    value = SimpleNamespace(
        requires_grad=False, is_cuda=True, dtype="float32", ndim=3,
        shape=(256, 32, 32), device="cuda", numel=lambda: 256*32*32,
        element_size=lambda: 4,
    )
    return value, SimpleNamespace(shape=(16, 256, 1, 1))


class CapacityConvAutocastTests(unittest.TestCase):
    def install_fixture(self, framework):
        source = textwrap.dedent(
            inspect.getsource(FakeAttention.standard_multihead_attention)
        )
        expected = conv.EXPECTED
        with patch.object(conv, "EXPECTED", hashlib.sha256(source.encode()).hexdigest()):
            restore = conv.install(
                FakeAttention, framework, lambda event: None, threshold_bytes=0
            )
        self.assertEqual(conv.EXPECTED, expected)
        return restore

    def test_cuda_autocast_uses_original_without_chunk_allocation(self):
        with patch.object(
            conv, "conv_rows", side_effect=AssertionError("No AMP chunk")
        ):
            restore = self.install_fixture(fake_framework(True))
            try:
                self.assertEqual(
                    FakeAttention().standard_multihead_attention(*fake_values()),
                    "original-convolution",
                )
            finally:
                restore()

    def test_no_autocast_preserves_the_existing_chunk_dispatch(self):
        result = SimpleNamespace(shape=(16, 32, 32))
        with patch.object(conv, "conv_rows", return_value=result) as chunk:
            restore = self.install_fixture(fake_framework(False))
            try:
                self.assertIs(
                    FakeAttention().standard_multihead_attention(*fake_values()), result
                )
                chunk.assert_called_once()
            finally:
                restore()

    def test_unknown_source_is_rejected_and_restore_is_exact(self):
        original = FakeAttention.standard_multihead_attention
        with self.assertRaises(ValueError):
            conv.install(
                FakeAttention, fake_framework(False), lambda event: None,
                threshold_bytes=0,
            )
        self.assertIs(FakeAttention.standard_multihead_attention, original)
        restore = self.install_fixture(fake_framework(False))
        self.assertIsNot(FakeAttention.standard_multihead_attention, original)
        restore()
        self.assertIs(FakeAttention.standard_multihead_attention, original)

    def test_dispatch_exception_allows_exact_explicit_restore(self):
        original = FakeAttention.standard_multihead_attention
        with patch.object(conv, "conv_rows", side_effect=RuntimeError("synthetic")):
            restore = self.install_fixture(fake_framework(False))
            try:
                with self.assertRaisesRegex(RuntimeError, "synthetic"):
                    FakeAttention().standard_multihead_attention(*fake_values())
            finally:
                restore()
        self.assertIs(FakeAttention.standard_multihead_attention, original)

    def test_helper_rejects_unsupported_geometry_and_row_budget(self):
        cases = (
            (SimpleNamespace(ndim=4), SimpleNamespace(ndim=4), 32),
            (
                SimpleNamespace(ndim=3),
                SimpleNamespace(ndim=4, shape=(16, 256, 3, 3)), 32,
            ),
            (
                SimpleNamespace(ndim=3),
                SimpleNamespace(ndim=4, shape=(16, 256, 1, 1)), 0,
            ),
        )
        for value, weight, rows in cases:
            with self.assertRaises(ValueError):
                conv.conv_rows(None, value, weight, None, rows)


if __name__ == "__main__":
    unittest.main()
