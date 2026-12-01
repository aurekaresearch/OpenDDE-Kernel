import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from opendde_kernel.integrations import opendde_stage2_pairformer as bridge


class Tensor:
    is_cuda = True
    ndim = 2
    requires_grad = False
    shape = (7, 449)
    dtype = "float32"
    def is_contiguous(self):
        return True


class Embedder:
    training = False
    def forward(self):
        self.calls = getattr(self, "calls", 0) + 1
        return self.value


class Model:
    def __init__(self):
        self.input_embedder = Embedder()
        self.input_embedder.value = Tensor()
    def forward(self, *args, **kwargs):
        return self.input_embedder.forward()


class InputOwnerTests(unittest.TestCase):
    def exercise(self, enabled, size=3, grad=False, training=False):
        calls = []
        fake = SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: grad,
            distributed=SimpleNamespace(get_global_rank=lambda g, rank: 5,
                broadcast=lambda value, **kw: calls.append(kw)))
        model = Model()
        model.input_embedder.training = training
        original = model.input_embedder.forward
        adapter = bridge.OpenDDEStage2PairformerAdapter()
        with patch.dict(os.environ, {"LIFERNEL_CP_REPLICATED_INPUT_OWNER": enabled}):
            with patch.dict(sys.modules, {"torch": fake}):
                with patch.object(bridge, "_active_cp_coordinates", return_value=("group", 1, size)):
                    adapter._patch_model_inference_route(model, None)
                    result = model.input_embedder.forward()
        self.assertIs(result, model.input_embedder.value)
        self.assertEqual(model.input_embedder.calls, 1)
        adapter.restore()
        self.assertEqual(model.input_embedder.forward, original)
        return calls

    def test_owner_is_cp_group_root_not_global_zero(self):
        self.assertEqual(self.exercise("1"), [dict(src=5, group="group")])

    def test_disabled_single_training_and_grad_do_not_broadcast(self):
        for args in (("0", 3, False, False), ("1", 1, False, False),
                     ("1", 3, True, False), ("1", 3, False, True)):
            self.assertEqual(self.exercise(*args), [])
