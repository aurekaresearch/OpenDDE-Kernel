"""CPU-only rewrite/lifetime tests; not numerical or full-model acceptance."""
import hashlib
import importlib.util
import inspect
from pathlib import Path
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch as mock_patch
import weakref


SPEC = importlib.util.spec_from_file_location(
    'confidence_lifetime_under_test', Path(__file__).resolve().parents[2]
    / 'src/opendde_kernel/integrations/_capacity/v040_confidence_distance_lifetime.py')
fix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fix)


class Tensor:
    def __init__(self, values, device='cuda:0', dtype='float32'):
        self.values, self.device, self.dtype = values, device, dtype

    def to(self, device, non_blocking=False):
        assert non_blocking is False
        return Tensor(self.values, device, self.dtype)

    def numel(self):
        return 1

    def element_size(self):
        return 4


class Torch:
    grad = False

    @classmethod
    def is_grad_enabled(cls):
        return cls.grad

    @staticmethod
    def stack(values, dim):
        assert dim == 0
        assert len({x.device for x in values}) == 1
        assert len({x.dtype for x in values}) == 1
        return Tensor(tuple(x.values for x in values), values[0].device, values[0].dtype)


torch = Torch


def sample_forward(self, x_pred_coords, z_trunk):
    z_trunk = self.private_pair(z_trunk)
    plddt_preds, pae_preds, pde_preds, resolved_preds = [], [], [], []
    for i in range(self.samples):
        plddt_pred, pae_pred, pde_pred, resolved_pred = self.sample(i, z_trunk)
        plddt_preds.append(plddt_pred)
        pae_preds.append(pae_pred)
        pde_preds.append(pde_pred)
        resolved_preds.append(resolved_pred)
    plddt_preds = torch.stack(plddt_preds, dim=0) if plddt_preds else None
    pae_preds = torch.stack(pae_preds, dim=0) if pae_preds else None
    pde_preds = torch.stack(pde_preds, dim=0) if pde_preds else None
    resolved_preds = torch.stack(resolved_preds, dim=0) if resolved_preds else None
    return plddt_preds, pae_preds, pde_preds, resolved_preds


def digest(function):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest()


class ConfidenceOutputLifetimeTest(unittest.TestCase):
    def tearDown(self):
        Torch.grad = False

    def owner(self, samples, enforce_lifetime=False, fail_at=None):
        owner = SimpleNamespace(samples=samples, training=False, refs=[], pair_ref=None)

        def private_pair(value):
            result = Tensor(value.values, value.device, value.dtype)
            owner.pair_ref = weakref.ref(result)
            return result

        def sample(index, pair):
            if enforce_lifetime:
                self.assertTrue(all(ref() is None for ref in owner.refs))
            if index == fail_at:
                raise RuntimeError('injected sample error')
            values = tuple(Tensor((index, kind), pair.device, pair.dtype) for kind in range(4))
            owner.refs.extend(weakref.ref(value) for value in values)
            return values

        owner.private_pair, owner.sample = private_pair, sample
        return owner

    def test_values_order_dtype_device_and_release_before_next_sample(self):
        for samples in (0, 1, 5):
            for dtype in ('float32', 'bfloat16'):
                with self.subTest(samples=samples, dtype=dtype):
                    owner = self.owner(samples, enforce_lifetime=True)
                    offloaded = []

                    def offload(value):
                        offloaded.append(value.values)
                        return value.to('cpu', non_blocking=False)

                    def stack(values, dim, device):
                        self.assertTrue(all(ref() is None for ref in owner.refs))
                        self.assertIsNone(owner.pair_ref())
                        self.assertTrue(all(value.device == 'cpu' for value in values))
                        return Torch.stack(values, dim).to(device=device, non_blocking=False)

                    candidate = fix.compile_output_forward(
                        sample_forward, offload, stack, expected=digest(sample_forward))
                    shared = Tensor('unchanged', device='cuda:3', dtype=dtype)
                    coords = Tensor(None, device='cuda:3', dtype=dtype)
                    actual = candidate(owner, coords, shared)
                    expected = sample_forward(self.owner(samples), coords, shared)
                    self.assertEqual(shared.values, 'unchanged')
                    self.assertEqual(len(offloaded), samples * 4)
                    for a, b in zip(actual, expected):
                        if samples:
                            self.assertEqual((a.values, a.device, a.dtype),
                                             (b.values, b.device, b.dtype))
                        else:
                            self.assertIsNone(a)

    def test_wrong_consumer_is_rejected_before_rewrite(self):
        with self.assertRaisesRegex(ValueError, 'fixed confidence'):
            fix.compile_output_forward(sample_forward, lambda value: value, Torch.stack)

    def test_training_and_autograd_keep_original_forward(self):
        for training, grad in ((True, False), (False, True), (True, True)):
            with self.subTest(training=training, grad=grad):
                owner = type('Owner', (), {'forward': lambda self: 'original'})
                original = owner.forward
                candidate_calls = []
                with mock_patch.object(fix, 'compile_output_forward', return_value=
                                       lambda *a, **k: candidate_calls.append(True)):
                    restore = fix.install_output(owner, Torch)
                instance = owner()
                instance.training, Torch.grad = training, grad
                try:
                    self.assertEqual(instance.forward(), 'original')
                    self.assertEqual(candidate_calls, [])
                finally:
                    restore()
                self.assertIs(owner.forward, original)

    def test_restoration_after_sample_failure(self):
        owner = type('Owner', (), {'forward': sample_forward})
        original = owner.forward
        compile_original = fix.compile_output_forward
        with mock_patch.object(fix, 'compile_output_forward', side_effect=lambda fn, offload, stack:
                               compile_original(fn, offload, stack, expected=digest(fn))):
            restore = fix.install_output(owner, Torch)
        instance = self.owner(5, enforce_lifetime=True, fail_at=2)
        try:
            with self.assertRaisesRegex(RuntimeError, 'injected sample error'):
                owner.forward(instance, Tensor(None), Tensor('unchanged'))
        finally:
            restore()
        self.assertIs(owner.forward, original)
        self.assertTrue(all(ref() is None for ref in instance.refs))

    def test_restore_rejects_scope_ownership_change(self):
        owner = type('Owner', (), {'forward': lambda self: 'original'})
        with mock_patch.object(fix, 'compile_output_forward', return_value=lambda *a: None):
            restore = fix.install_output(owner, Torch)
        replacement = lambda self: 'other owner'
        owner.forward = replacement
        with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
            restore()
        self.assertIs(owner.forward, replacement)


if __name__ == '__main__':
    unittest.main()
