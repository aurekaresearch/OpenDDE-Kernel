import gc
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from opendde_kernel.integrations._capacity import v040_dead_trunk_features as member


class Tensor:
    def __init__(self, device='cpu'):
        self.device = SimpleNamespace(type=device)


class DeadFeatureTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: False,
                                     cuda=SimpleNamespace(memory_allocated=lambda: 0))
        self.model = SimpleNamespace(training=False)

    def test_no_ownership_leaves_direct_gpu_features_untouched(self):
        features = dict(template_distogram=Tensor('cuda'), msa=Tensor('cuda'))
        member.release(self.model, 'inference', features, features, self.torch, self.fail)
        self.assertEqual(len(features), 2)

    def test_private_aliases_release_storage_but_keep_live_features(self):
        raw = dict(template_distogram=Tensor(), msa=Tensor(), relp=Tensor())
        residue = {k: Tensor('cuda') for k in raw}
        structural = dict(residue)
        ref = weakref.ref(residue['template_distogram'])
        token = member._OWNED.set(True)
        events = []
        try:
            member.release(self.model, 'inference', structural, residue, self.torch, events.append)
        finally:
            member._OWNED.reset(token)
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(set(residue), {'relp'})
        self.assertEqual(set(structural), {'relp'})
        self.assertEqual(set(raw), {'template_distogram', 'msa', 'relp'})
        self.assertEqual(len(events), 1)

    def test_training_grad_and_mode_do_not_release(self):
        for mode, training, grad in [('train', False, False), ('inference', True, False),
                                      ('inference', False, True)]:
            features = dict(msa=Tensor('cuda'))
            self.model.training = training
            self.torch.is_grad_enabled = lambda: grad
            token = member._OWNED.set(True)
            try:
                member.release(self.model, mode, features, features, self.torch, self.fail)
            finally:
                member._OWNED.reset(token)
            self.assertIn('msa', features)

    def test_runner_context_is_scoped_and_resets_after_exception(self):
        observations = []
        class Runner:
            device = SimpleNamespace(type='cuda')
            model = self.model
            def predict(self, data):
                observations.append(member._OWNED.get())
                if data.get('raise'):
                    raise RuntimeError('controlled')
                return data
        original = Runner.predict
        with patch.object(member, '_validate_runner'):
            restore = member.install(Runner, self.torch)
        try:
            data = dict(input_feature_dict=dict(msa=Tensor()))
            self.assertIs(Runner().predict(data), data)
            Runner().predict(dict(input_feature_dict=dict(msa=Tensor('cuda'))))
            with self.assertRaises(RuntimeError):
                Runner().predict(dict(data, **{'raise': True}))
            self.assertFalse(member._OWNED.get())
        finally:
            restore()
        self.assertEqual(observations, [True, False, True])
        self.assertIs(Runner.predict, original)

    def test_unknown_runner_rejected_before_mutation(self):
        class Runner:
            def predict(self, data):
                return data
        original = Runner.predict
        with self.assertRaises(ValueError):
            member.install(Runner, self.torch)
        self.assertIs(Runner.predict, original)

    def test_nested_gpu_and_unknown_containers_fail_closed(self):
        self.assertTrue(member._cpu_features(dict(a=dict(b=Tensor()), c=1), self.torch))
        self.assertFalse(member._cpu_features(dict(a=dict(b=Tensor('cuda'))), self.torch))
        self.assertFalse(member._cpu_features(dict(a=[Tensor()]), self.torch))


if __name__ == '__main__':
    unittest.main()
