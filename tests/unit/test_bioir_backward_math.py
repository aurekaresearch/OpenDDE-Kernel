"""CPU proof for the analytical backward used around BioIR forward state."""

from __future__ import annotations

import math
import tempfile
import unittest
from unittest.mock import patch

import torch

from opendde_kernel.distributed.bioir_ring import (
    _bioir_attention_backward_bf16_tile_impl,
    _bioir_attention_backward_cudnn_tile,
    _bioir_attention_backward_tile_impl,
    _resolve_bioir_backward_engine,
    _resolve_bioir_backward_finite_mask,
    _resolve_bioir_backward_tiles,
    _resolve_training_ring_backward_engine,
    _training_exact_forward_enabled,
    _training_exact_library_paths,
    _use_strided_ending_backward,
)
from opendde_kernel.ops.bioir_backward import _native_backward_operator_name
from opendde_kernel.ops.cudnn_attention_backward import _chunk_outer_for_workspace


class BioIRBackwardMathTests(unittest.TestCase):
    def test_cudnn_workspace_chunk_is_derived_from_plan_budget(self):
        self.assertEqual(_chunk_outer_for_workspace(64, 900, 1_000), 64)
        self.assertEqual(_chunk_outer_for_workspace(64, 2_000, 1_000), 28)
        self.assertEqual(_chunk_outer_for_workspace(3, 100_000, 1), 1)

    def test_internal_cudnn_route_uses_trusted_prefix_contract(self):
        values = [object() for _ in range(8)]
        with patch(
            "opendde_kernel.ops.cudnn_attention_backward.cudnn_attention_backward",
            return_value=("dq", "dk", "dv", "db"),
        ) as backward:
            actual = _bioir_attention_backward_cudnn_tile(*values, 0.125)
        self.assertEqual(actual, ("dq", "dk", "dv", "db"))
        backward.assert_called_once_with(
            *values,
            0.125,
            trusted_prefix_mask=True,
        )

    def test_ring_backward_uses_native_default_and_allows_efficient_diagnostic(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_training_ring_backward_engine(
                    193, bias_head_stride=385 * 193
                ),
                "native",
            )
        with patch.dict(
            "os.environ",
            {"LIFERNEL_TRAINING_RING_BACKWARD_ENGINE": "efficient"},
            clear=True,
        ):
            self.assertEqual(
                _resolve_training_ring_backward_engine(
                    193, bias_head_stride=385 * 193
                ),
                "efficient",
            )

    def test_ring_backward_rejects_cueq_product_route(self):
        with patch.dict(
            "os.environ",
            {"LIFERNEL_TRAINING_RING_BACKWARD_ENGINE": "cueq"},
            clear=True,
        ), self.assertRaisesRegex(ValueError, "benchmark-only"):
            _resolve_training_ring_backward_engine(
                192, bias_head_stride=384 * 192
            )

    def test_ring_backward_accepts_public_cudnn_research_route(self):
        with patch.dict(
            "os.environ",
            {"LIFERNEL_TRAINING_RING_BACKWARD_ENGINE": "cudnn"},
            clear=True,
        ):
            self.assertEqual(
                _resolve_training_ring_backward_engine(
                    192, bias_head_stride=384 * 192
                ),
                "cudnn",
            )

    def test_ring_backward_accepts_packaged_native_fast_route(self):
        with patch.dict(
            "os.environ",
            {"LIFERNEL_TRAINING_RING_BACKWARD_ENGINE": "native-fast"},
            clear=True,
        ):
            self.assertEqual(
                _resolve_training_ring_backward_engine(
                    192, bias_head_stride=384 * 192
                ),
                "dual",
            )

    def test_native_backward_keeps_row_atomic_as_diagnostic_only(self):
        self.assertEqual(_native_backward_operator_name(), "backward")
        self.assertEqual(
            _native_backward_operator_name(row_atomic=True),
            "backward_row_atomic",
        )

    def test_native_fast_selects_packaged_dual_mainloop(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_engine("native-fast", 384),
                "dual",
            )

    def test_strided_ending_backward_uses_measured_sequence_crossover(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertTrue(_use_strided_ending_backward(385))
            self.assertFalse(_use_strided_ending_backward(512))
        with patch.dict(
            "os.environ",
            {"LIFERNEL_BIOIR_BACKWARD_STRIDED_ENDING": "1"},
            clear=True,
        ):
            self.assertTrue(_use_strided_ending_backward(1024))
        with patch.dict(
            "os.environ",
            {"LIFERNEL_BIOIR_BACKWARD_STRIDED_ENDING": "0"},
            clear=True,
        ):
            self.assertFalse(_use_strided_ending_backward(128))

    def test_exact_training_forward_is_explicit_and_requires_both_libraries(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(_training_exact_forward_enabled())
            with self.assertRaisesRegex(ValueError, "requires both"):
                _training_exact_library_paths()
        with patch.dict(
            "os.environ",
            {
                "LIFERNEL_TRAINING_EXACT_FORWARD": "1",
                "LIFERNEL_EXACT_ENDING_LIBRARY": "/tmp/core.so",
                "LIFERNEL_EXACT_METADATA_LIBRARY": "/tmp/metadata.so",
            },
            clear=True,
        ):
            self.assertTrue(_training_exact_forward_enabled())
            self.assertEqual(
                _training_exact_library_paths(),
                ("/tmp/core.so", "/tmp/metadata.so"),
            )

    def test_finite_mask_auto_gate_is_large_efficient_only(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(
                _resolve_bioir_backward_finite_mask(
                    "efficient", mask_is_full=False, queries=512
                )
            )
            self.assertTrue(
                _resolve_bioir_backward_finite_mask(
                    "efficient", mask_is_full=False, queries=768
                )
            )
            self.assertFalse(
                _resolve_bioir_backward_finite_mask(
                    "efficient", mask_is_full=True, queries=768
                )
            )
            self.assertFalse(
                _resolve_bioir_backward_finite_mask(
                    "inductor", mask_is_full=False, queries=768
                )
            )

    def test_finite_mask_gate_can_be_disabled_or_forced(self):
        with patch.dict(
            "os.environ", {"LIFERNEL_BIOIR_BACKWARD_FINITE_MASK": "0"}, clear=True
        ):
            self.assertFalse(
                _resolve_bioir_backward_finite_mask(
                    "efficient", mask_is_full=False, queries=1024
                )
            )
        with patch.dict(
            "os.environ", {"LIFERNEL_BIOIR_BACKWARD_FINITE_MASK": "1"}, clear=True
        ):
            self.assertTrue(
                _resolve_bioir_backward_finite_mask(
                    "efficient", mask_is_full=False, queries=128
                )
            )

    def test_efficient_backward_reuses_the_full_query_when_budget_allows(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "efficient",
                    rows=256,
                    queries=1024,
                    heads=4,
                    keys=1024,
                    full_query_is_safe=True,
                ),
                (1024, 64),
            )

    def test_efficient_backward_bounds_query_by_workspace(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "efficient",
                    rows=4,
                    queries=16384,
                    heads=4,
                    keys=16384,
                    full_query_is_safe=True,
                ),
                (4096, 1),
            )

    def test_efficient_backward_keeps_small_query_tile_below_crossover(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "efficient",
                    rows=128,
                    queries=512,
                    heads=4,
                    keys=512,
                    full_query_is_safe=True,
                ),
                (128, 128),
            )

    def test_inductor_and_explicit_backward_tiles_remain_available(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "inductor",
                    rows=256,
                    queries=1024,
                    heads=4,
                    keys=1024,
                    full_query_is_safe=False,
                ),
                (128, 128),
            )
        with patch.dict(
            "os.environ",
            {
                "LIFERNEL_BIOIR_BACKWARD_QUERY_TILE": "32",
                "LIFERNEL_BIOIR_BACKWARD_OUTER_TILE": "17",
            },
            clear=True,
        ):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "efficient",
                    rows=256,
                    queries=1024,
                    heads=4,
                    keys=1024,
                    full_query_is_safe=False,
                ),
                (32, 17),
            )

    def test_short_rows_use_consistent_backward_capability_fallback(self):
        with patch.dict("os.environ", {}, clear=False):
            self.assertEqual(
                _resolve_bioir_backward_engine("efficient", 16), "inductor"
            )
            self.assertEqual(
                _resolve_bioir_backward_engine("efficient", 64), "efficient"
            )
            self.assertEqual(
                _resolve_bioir_backward_engine("inductor", 16), "inductor"
            )
            self.assertEqual(
                _resolve_bioir_backward_engine("cueq", 16), "cueq"
            )
            self.assertEqual(
                _resolve_bioir_backward_engine("dual", 384), "dual"
            )
            self.assertEqual(
                _resolve_bioir_backward_engine("cudnn", 384), "cudnn"
            )

    def test_auto_backward_uses_native_when_aot_library_is_installed(self):
        with tempfile.NamedTemporaryFile() as library, patch.dict(
            "os.environ",
            {"LIFERNEL_CUDA_LIBRARY": library.name},
            clear=False,
        ):
            self.assertEqual(
                _resolve_bioir_backward_engine(
                    "auto", 221, bias_head_stride=221 * 221
                ),
                "native",
            )

    def test_auto_backward_falls_back_without_aot_library(self):
        with patch.dict(
            "os.environ",
            {"LIFERNEL_CUDA_LIBRARY": "/missing/lifernel_cuda.so"},
            clear=False,
        ):
            self.assertEqual(
                _resolve_bioir_backward_engine(
                    "auto", 221, bias_head_stride=221 * 221
                ),
                "inductor",
            )

    def test_native_backward_has_dynamic_shape_tiles(self):
        self.assertEqual(
            _resolve_bioir_backward_engine("native", 237),
            "native",
        )
        self.assertEqual(
            _resolve_bioir_backward_tiles(
                "native",
                rows=237,
                queries=237,
                heads=4,
                keys=237,
                full_query_is_safe=False,
            ),
            (237, 237),
        )

    def test_analytical_backward_uses_full_query_below_large_n_boundary(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                _resolve_bioir_backward_tiles(
                    "inductor",
                    rows=237,
                    queries=237,
                    heads=16,
                    keys=237,
                    full_query_is_safe=False,
                )[0],
                237,
            )

    def test_unknown_backward_engine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "auto, inductor"):
            _resolve_bioir_backward_engine("unknown", 384)

    def test_backward_capability_boundary_is_configurable_and_validated(self):
        with patch.dict(
            "os.environ", {"LIFERNEL_BIOIR_EFFICIENT_MIN_SEQUENCE": "32"}
        ):
            self.assertEqual(
                _resolve_bioir_backward_engine("efficient", 32), "efficient"
            )
        with patch.dict(
            "os.environ", {"LIFERNEL_BIOIR_EFFICIENT_MIN_SEQUENCE": "0"}
        ), self.assertRaisesRegex(ValueError, "must be positive"):
            _resolve_bioir_backward_engine("efficient", 32)

    def test_tile_derivative_matches_attention_autograd(self):
        generator = torch.Generator().manual_seed(904_221)
        shape = (3, 2, 5, 4)
        query = torch.randn(shape, generator=generator, requires_grad=True)
        key = torch.randn(shape, generator=generator, requires_grad=True)
        value = torch.randn(shape, generator=generator, requires_grad=True)
        bias = torch.randn(2, 5, 5, generator=generator, requires_grad=True)
        mask = torch.tensor(
            [[True, True, True, True, True],
             [True, True, True, False, False],
             [True, True, True, True, False]],
        )
        scale = 1.0 / math.sqrt(shape[-1])
        score = torch.matmul(query, key.transpose(-1, -2)) * scale
        score = score + bias.unsqueeze(0)
        score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
        probability = score.softmax(dim=-1)
        output = torch.matmul(probability, value)
        lse = score.logsumexp(dim=-1, keepdim=True)
        grad_output = torch.randn(output.shape, generator=generator)
        expected = torch.autograd.grad(
            output,
            (query, key, value, bias),
            grad_output,
        )
        actual = _bioir_attention_backward_tile_impl(
            query.detach(),
            key.detach(),
            value.detach(),
            bias.detach(),
            mask,
            lse.detach(),
            output.detach(),
            grad_output,
            scale,
        )
        for observed, reference in zip(actual, expected):
            torch.testing.assert_close(observed, reference, rtol=2e-6, atol=2e-6)

    def test_bf16_tensor_core_derivative_is_finite_and_close(self):
        generator = torch.Generator().manual_seed(904_222)
        shape = (3, 2, 7, 8)
        query = torch.randn(shape, generator=generator, dtype=torch.bfloat16)
        key = torch.randn(shape, generator=generator, dtype=torch.bfloat16)
        value = torch.randn(shape, generator=generator, dtype=torch.bfloat16)
        bias = torch.randn(
            2, 7, 7, generator=generator, dtype=torch.bfloat16
        ).float()
        mask = torch.tensor(
            [
                [True, True, True, True, True, True, True],
                [True, True, True, True, True, False, False],
                [True, True, True, True, True, True, False],
            ],
        )
        scale = 1.0 / math.sqrt(shape[-1])
        score = torch.matmul(
            query.float(), key.float().transpose(-1, -2)
        ) * scale
        score = score + bias.unsqueeze(0)
        score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
        probability = score.softmax(dim=-1)
        output = torch.matmul(probability, value.float()).to(torch.bfloat16)
        lse = score.logsumexp(dim=-1, keepdim=True)
        grad_output = torch.randn(
            output.shape, generator=generator, dtype=torch.bfloat16
        )
        reference = _bioir_attention_backward_tile_impl(
            query.float(),
            key.float(),
            value.float(),
            bias,
            mask,
            lse,
            output.float(),
            grad_output.float(),
            scale,
        )
        actual = _bioir_attention_backward_bf16_tile_impl(
            query,
            key,
            value,
            bias,
            mask,
            lse,
            output,
            grad_output,
            scale,
        )
        for observed, expected in zip(actual, reference):
            self.assertTrue(bool(torch.isfinite(observed).all()))
            torch.testing.assert_close(
                observed.float(), expected.float(), rtol=0.04, atol=0.04
            )


if __name__ == "__main__":
    unittest.main()
