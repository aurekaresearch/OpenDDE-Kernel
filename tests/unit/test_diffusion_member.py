import random
from types import MethodType, SimpleNamespace
import unittest
import numpy as np
from opendde_kernel.integrations.diffusion_member import BioIRDiffusionBinding


class Module:
    def forward(self):
        return "source"


class DiffusionMemberTests(unittest.TestCase):
    def setUp(self):
        self.cpu = np.array([1])
        self.gpu = np.array([2])
        self.torch = SimpleNamespace(get_rng_state=lambda:self.cpu.copy(),
            set_rng_state=lambda x:setattr(self,"cpu",x.copy()), equal=np.array_equal,
            cuda=SimpleNamespace(is_available=lambda:True,
                get_rng_state_all=lambda:[self.gpu.copy()],
                set_rng_state_all=lambda x:setattr(self,"gpu",x[0].copy())))
        self.model = SimpleNamespace(diffusion_module=Module())
        self.releases = []

    def install(self, *, root_model, module, site):
        original = module.forward
        random.random(); np.random.random()
        self.cpu[0], self.gpu[0] = 41, 42
        module.forward = MethodType(lambda self:"bioir", module)
        module._lifernel_bioir_diffusion_atom_cache_v1 = dict(key=object(),value=object(),inputs=object())
        return True, original

    def binding(self, install=None):
        return BioIRDiffusionBinding(self.model,self.torch,install=install or self.install,
            release=lambda m:self.releases.append(m),
            report=lambda m:[dict(site="diffusion_module",calls=400,fallbacks=0,active="bioir")])

    def test_rng_restore_lifetime_and_forward_ownership(self):
        original = self.model.diffusion_module.forward
        py, np_state = random.getstate(), np.random.get_state()
        binding = self.binding()
        self.assertTrue(binding.report()["rng_restored"])
        self.assertEqual(random.getstate(),py)
        np.testing.assert_array_equal(np.random.get_state()[1],np_state[1])
        self.assertEqual((self.cpu[0],self.gpu[0]),(1,2))
        binding.release_rollout()
        self.assertEqual(self.model.diffusion_module._lifernel_bioir_diffusion_atom_cache_v1,
                         dict(key=None,value=None))
        self.assertEqual(binding.report()["rollout_releases"],1)
        binding.restore()
        self.assertEqual(self.model.diffusion_module.forward,original)

    def test_declined_constructor_cleans_up_and_preserves_rng(self):
        original = self.model.diffusion_module.forward
        def decline(**kwargs):
            self.install(**kwargs)
            return False, original
        with self.assertRaisesRegex(RuntimeError,"did not install"):
            self.binding(decline)
        self.assertEqual(self.model.diffusion_module.forward,original)
        self.assertEqual((self.cpu[0],self.gpu[0]),(1,2))
        self.assertEqual(len(self.releases),1)

    def test_foreign_forward_cannot_be_restored_or_released(self):
        binding = self.binding()
        self.model.diffusion_module.forward = lambda:None
        for action in (binding.restore,binding.release_rollout):
            with self.assertRaisesRegex(RuntimeError,"ownership changed"):
                action()

    def test_no_cuda_does_not_query_cuda_rng(self):
        self.torch.cuda = SimpleNamespace(is_available=lambda:False)
        self.assertTrue(self.binding().rng_restored)
