"""Unit tests for interface-based cp_owned_trunk_rows installation and OpenDDE 2.0.0 compatibility."""
from types import SimpleNamespace
import unittest

import torch

from opendde_kernel.integrations import cp_owned_trunk_rows as trunk_rows


def _make_template_embedder():
    class _TemplateEmbedder:
        def __init__(self):
            self.n_blocks = 0
            self.layernorm_z = lambda x: x
            self.linear_no_bias_z = lambda x: x
            self.linear_no_bias_a = lambda x: x
            self.pairformer_stack = lambda *a, **k: (None, a[1])
            self.layernorm_v = lambda x: x
            self.linear_no_bias_u = lambda x: x
            self.relu = lambda x: x
            self.forward = (
                lambda features, z, pair_mask=None, triangle_attention='torch',
                triangle_multiplicative='torch', chunk_size=None: z
            )

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    return _TemplateEmbedder()


class PublicV2Model:
    """Mimics public OpenDDE 2.0.0 without train_confidence_only / use_constraint_embedder."""
    def __init__(self, *, raise_type_error=False):
        self.training = False
        self.raise_type_error = raise_type_error
        self.calls = []
        self.input_embedder = lambda *a, **k: None
        self.relative_position_encoding = lambda *a, **k: None
        self.template_embedder = _make_template_embedder()
        self.msa_module = lambda *a, **k: None
        self.pairformer_stack = lambda *a, **k: (None, None)
        self.layernorm_z_cycle = lambda x: x
        self.layernorm_s = lambda x: x
        self.linear_no_bias_sinit = lambda x: x
        self.linear_no_bias_zinit1 = lambda x: x
        self.linear_no_bias_zinit2 = lambda x: x
        self.linear_no_bias_token_bond = lambda x: x
        self.linear_no_bias_z_cycle = lambda x: x
        self.linear_no_bias_s = lambda x: x
        self.configs = SimpleNamespace(triangle_multiplicative='torch', triangle_attention='torch')

    def get_pairformer_output(
        self,
        input_feature_dict,
        N_cycle,
        chunk_size=None,
        enable_grad_last_cycle=False,
    ):
        self.calls.append((N_cycle, enable_grad_last_cycle))
        if self.raise_type_error:
            raise TypeError('inner business TypeError')
        return ('original', N_cycle, enable_grad_last_cycle)


class OwnedTrunkRowsTests(unittest.TestCase):
    def setUp(self):
        self.orig_env = {
            k: trunk_rows.os.environ.get(k)
            for k in (
                'LIFERNEL_CP_OWNED_TRUNK_ROWS',
                'LIFERNEL_CP_OWNED_DIFFUSION_PAIR',
                'LIFERNEL_CP_DIFFUSION_QUERY_SHARD',
                'LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY',
            )
        }
        trunk_rows.os.environ['LIFERNEL_CP_OWNED_TRUNK_ROWS'] = '1'
        trunk_rows.os.environ['LIFERNEL_CP_OWNED_DIFFUSION_PAIR'] = '1'
        trunk_rows.os.environ['LIFERNEL_CP_DIFFUSION_QUERY_SHARD'] = '1'
        trunk_rows.os.environ['LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY'] = '0'

    def tearDown(self):
        for k, v in self.orig_env.items():
            if v is None:
                trunk_rows.os.environ.pop(k, None)
            else:
                trunk_rows.os.environ[k] = v

    def test_public_v2_install_instance_scoped_and_restorable(self):
        model = PublicV2Model()
        other = PublicV2Model()
        adapter = SimpleNamespace(_attribute_patches=[])
        trunk_rows.install(adapter, model, topology=None, coordinates=lambda _: (None, 0, 4))
        # Class attribute is not mutated; another instance is completely untouched.
        self.assertEqual(
            other.get_pairformer_output({'token_index': torch.arange(8)}, 2, None, enable_grad_last_cycle=True),
            ('original', 2, True),
        )
        with torch.no_grad():
            # enable_grad_last_cycle=True on owned model raises RuntimeError (not AttributeError)
            with self.assertRaises(RuntimeError):
                model.get_pairformer_output({'token_index': torch.arange(8)}, 2, enable_grad_last_cycle=True)
            # Distance/other constraint_feature on OpenDDE 2.0.0 is explicitly rejected (P0-01)
            with self.assertRaises(RuntimeError):
                model.get_pairformer_output(
                    {'token_index': torch.arange(8), 'constraint_feature': {'distance': torch.zeros(8, 8, 5)}},
                    2,
                )
            # Empty/None constraint_feature is allowed to pass guard (small n falls back cleanly)
            self.assertEqual(
                model.get_pairformer_output({'token_index': torch.arange(2), 'constraint_feature': {}}, 2),
                ('original', 2, False),
            )
        # Restore patches cleanly
        for owner, attr, orig in reversed(adapter._attribute_patches):
            setattr(owner, attr, orig)
        self.assertEqual(
            model.get_pairformer_output({'token_index': torch.arange(8)}, 2, enable_grad_last_cycle=True),
            ('original', 2, True),
        )

    def test_inner_type_error_not_swallowed_or_retried(self):
        model = PublicV2Model(raise_type_error=True)
        adapter = SimpleNamespace(_attribute_patches=[])
        trunk_rows.install(adapter, model, topology=None, coordinates=lambda _: (None, 0, 4))
        with torch.no_grad():
            with self.assertRaisesRegex(TypeError, 'inner business TypeError'):
                model.get_pairformer_output({'token_index': torch.arange(2)}, 2)
        self.assertEqual(model.calls, [(2, False)])

    def test_incompatible_signatures_and_missing_attrs_rejected(self):
        # Missing attributes raises ValueError (never raw AttributeError)
        class EmptyModel:
            pass
        with self.assertRaises(ValueError):
            trunk_rows.install(SimpleNamespace(_attribute_patches=[]), EmptyModel(), None, lambda _: (None, 0, 4))

        # Positional-only 2-arg get_pairformer_output rejected by Signature.bind
        class BadSigModel(PublicV2Model):
            def get_pairformer_output(self, a, b):
                return None
        with self.assertRaises(ValueError):
            trunk_rows.install(SimpleNamespace(_attribute_patches=[]), BadSigModel(), None, lambda _: (None, 0, 4))

        # Template forward missing triangle kwargs rejected by Signature.bind
        bad_tmpl = PublicV2Model()
        bad_tmpl.template_embedder.forward = lambda features, z: z
        with self.assertRaises(ValueError):
            trunk_rows.install(SimpleNamespace(_attribute_patches=[]), bad_tmpl, None, lambda _: (None, 0, 4))

        # Owned boundary requires run_confidence_head & run_distogram_contact_stage
        trunk_rows.os.environ['LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY'] = '1'
        with self.assertRaises(ValueError):
            trunk_rows.install(SimpleNamespace(_attribute_patches=[]), PublicV2Model(), None, lambda _: (None, 0, 4))

    def test_trunk_cache_and_pre_cache_constraint_guard(self):
        # Installing with OPENDDE_TRUNK_CACHE active is explicitly rejected
        trunk_rows.os.environ['OPENDDE_TRUNK_CACHE'] = '/tmp/fake_cache'
        try:
            with self.assertRaises(RuntimeError):
                trunk_rows.install(SimpleNamespace(_attribute_patches=[]), PublicV2Model(), None, lambda _: (None, 0, 4))
        finally:
            trunk_rows.os.environ.pop('OPENDDE_TRUNK_CACHE', None)

        # Even if _trunk_with_cache exists and would hit cache, constraint_feature is blocked BEFORE cache lookup
        cache_called = []
        model = PublicV2Model()
        model._trunk_with_cache = lambda feats, *a, **k: (cache_called.append(True), 'cached')[1]
        adapter = SimpleNamespace(_attribute_patches=[])
        trunk_rows.install(adapter, model, topology=None, coordinates=lambda _: (None, 0, 4))
        with self.assertRaises(RuntimeError):
            model._trunk_with_cache({'token_index': torch.arange(8), 'constraint_feature': {'distance': torch.zeros(8, 8, 5)}})
        self.assertEqual(cache_called, [])

    def test_copy_template_inputs_matches_empty_rank_fallback(self):
        from opendde_kernel.integrations import cp_owned_confidence_rows as conf_rows
        orig_size = conf_rows.os.environ.get('LIFERNEL_CP_SIZE')
        conf_rows.os.environ['LIFERNEL_CP_SIZE'] = '4'
        try:
            called = []
            def fake_ordinary(feats, dev, non_blocking=False):
                called.append(feats['token_index'].shape[-1])
                return {'moved': True}
            # For CP=4, n=5,6,9 have empty last rank ((4-1)*ceil(n/4) >= n) and must use full ordinary copy
            for n in (3, 5, 6, 9):
                feats = {'token_index': torch.arange(n), 'token_bonds': torch.zeros(n, n)}
                out = conf_rows.copy_template_inputs(feats, 'cuda:0', fake_ordinary, torch)
                self.assertEqual(out, {'moved': True})
            self.assertEqual(called, [3, 5, 6, 9])
            # For n=4,7,8 all 4 ranks are non-empty, so token_bonds stays on CPU
            for n in (4, 7, 8):
                feats = {'token_index': torch.arange(n), 'token_bonds': torch.zeros(n, n)}
                out = conf_rows.copy_template_inputs(feats, 'cuda:0', lambda v, d, non_blocking=False: v, torch)
                self.assertIs(out['token_bonds'], feats['token_bonds'])
        finally:
            if orig_size is None:
                conf_rows.os.environ.pop('LIFERNEL_CP_SIZE', None)
            else:
                conf_rows.os.environ['LIFERNEL_CP_SIZE'] = orig_size


if __name__ == '__main__':
    unittest.main()
