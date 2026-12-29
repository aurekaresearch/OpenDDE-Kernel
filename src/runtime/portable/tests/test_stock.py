"""Exercise real OpenDDE v2 modules without requiring a target or a GPU."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from ode_portable.adapter import Adapter, Recycles
from opendde.model.modules.pairformer import PairformerStack
from opendde.model.opendde import OpenDDE
from torch import nn
from torch.nn import functional as F


class Math:
    # CPU oracle for the adapter wiring. Separate tests exercise the Triton code.
    @staticmethod
    def pack(x):
        return x

    @staticmethod
    def linear(x, w):
        return F.linear(x, w)

    @staticmethod
    def gated(x, w, *, triangle_mode):
        a, b = F.linear(x, w).chunk(2, -1)
        if triangle_mode:
            return torch.stack(
                [y.permute(2, 0, 1) for y in (a.sigmoid() * b).chunk(2, -1)]
            )
        return F.silu(a) * b

    @staticmethod
    def contract(ab, n, outgoing, norm):
        a, b = ab
        y = a @ b.mT if outgoing else a.mT @ b
        return norm(y.permute(1, 2, 0))

    @staticmethod
    def attend(packed, bias, ids):
        r, n, _ = packed.shape
        q, k, v, g = [
            x.transpose(1, 2) for x in packed.reshape(r, n, 4, 16, 32).unbind(2)
        ]
        y = (q @ k.transpose(-1, -2) / 32**0.5 + bias.permute(2, 0, 1)).softmax(-1)
        out = ((y @ v) * g.sigmoid()).transpose(1, 2)
        out[:, :, ~torch.isin(torch.arange(16), ids)] = 0
        return out.flatten(-2)


def model_fixture():
    # Real stock recycle loop + stack. Only the upstream FE, MSA and template
    # are stubs. Layers have independent modules with shared synthetic parameters.
    m = OpenDDE.__new__(OpenDDE)
    nn.Module.__init__(m)
    m.configs = SimpleNamespace(
        triangle_attention="torch", triangle_multiplicative="torch"
    )
    m.input_embedder = lambda data, chunk_size: data["x"]
    m.template_embedder = SimpleNamespace(n_blocks=0)
    m.msa_module = lambda data, z, s, **kw: z
    m.layernorm_s = m.layernorm_z_cycle = nn.Identity()
    m.linear_no_bias_sinit = m.relative_position_encoding = nn.Identity()
    m.linear_no_bias_zinit1 = m.linear_no_bias_zinit2 = nn.Identity()
    m.linear_no_bias_token_bond = lambda x: x
    m.linear_no_bias_z_cycle = m.linear_no_bias_s = torch.zeros_like
    stack = PairformerStack(n_blocks=1, c_z=512, c_s=512, hidden_scale_up=True)
    m.pairformer_stack = stack
    block = stack.blocks[0]
    for ta in (block.tri_att_start, block.tri_att_end):
        nn.init.normal_(ta.mha.linear_o.weight, std=0.01)
    return m.eval()


@torch.no_grad()
def test_triangle_and_chunking():
    torch.manual_seed(774)
    model = model_fixture()
    adapter = Adapter(model, Math, False, False)
    adapter.schedule = Recycles(False)
    adapter.used, adapter.executed, adapter.projections = set(), 0, 0
    for n in (3, 6, 17):
        x = torch.randn(n, n, 512)
        for d, ta in enumerate(
            [
                model.pairformer_stack.blocks[0].tri_att_start,
                model.pairformer_stack.blocks[0].tri_att_end,
            ]
        ):
            ref = ta(x)
            y = adapter.attention(d, ta, x, chunk_size=2)
            torch.testing.assert_close(y, ref, atol=2e-6, rtol=2e-5)
            assert y.abs().max() > 0
            with pytest.raises(RuntimeError):
                adapter.attention(d, ta, x, mask=torch.ones(n, n))
    ta.mha.linear_g.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="changed"):
        adapter.attention(d, ta, x)


@torch.no_grad()
def test_recycle_integration():
    torch.manual_seed(75)
    model = model_fixture()
    stack = model.pairformer_stack
    source = stack.blocks[0]
    for _ in range(47):
        stack.blocks.append(deepcopy(source, {id(p): p for p in source.parameters()}))
    stack.n_blocks = 48
    data = {
        "x": torch.randn(2, 512),
        "token_bonds": torch.zeros(2, 2),
        "relp": torch.randn(2, 2, 512),
    }
    orig = model.get_pairformer_output
    adapter = Adapter(model, Math, True, True)
    for seed in (101, 102):
        with adapter.seed(seed):
            _, s, z = model.get_pairformer_output(data, N_cycle=10)
        assert model.get_pairformer_output == orig
        assert "forward" not in vars(source.tri_att_start)
        rec = adapter.records[-1]
        # The synthetic stack has constant inputs. Switching to compressed
        # heads in cycle three changes its output by a backend-dependent amount.
        # The next two compressed cycles always repeat the exact same update.
        single, pair = rec["drift"][2]
        assert single == 0 and 0 < pair < float("inf")
        assert rec["drift"][3] == [0.0, 0.0]
        # With the zero recycle projections this fixture has two states.
        # Returning to full width reverses the same transition. If the
        # tentative last pass fails, cycle seven is compressed again, then
        # the last three are full width and the run reaches its hard limit.
        full, compact = 1536, 1204
        if pair <= 0.04:
            heads = [full, full, compact, compact, full]
        else:
            heads = [full, full, compact, compact, compact, full, compact, full, full, full]
        expected = len(heads)
        assert rec["cycles"] == expected
        assert rec["heads"] == heads
        assert len(rec["drift"]) == expected
        for step in range(2, expected):
            drift = pair if heads[step - 1] != heads[step] else 0.0
            assert rec["drift"][step] == pytest.approx([0.0, drift], rel=1e-6, abs=0.0)
        assert rec["packed_weights"] == 48 * 5
        assert rec["linear_calls"] == 48 * 5 * expected
        assert s.isfinite().all() and z.isfinite().all()
    with pytest.raises(RuntimeError, match="missing full"), adapter.seed(105):
        pass
    assert adapter.schedule is None and model.get_pairformer_output == orig


def test_featurizer_uses_the_msa_interface_without_reading_source(tmp_path, monkeypatch):
    from ode_portable.multimodal import _job_featurize
    from opendde.data.inference import featurizer as stock

    featurizer = object.__new__(stock.InferenceFeaturizer)
    featurizer.use_msa = True
    local = _job_featurize(featurizer)
    assert local.__func__ is not featurizer.featurize.__func__
    assert local.__self__ is featurizer

    unknown = tmp_path / "featurizer.py"
    unknown.write_text("# unreviewed source")
    monkeypatch.setattr(stock, "__file__", str(unknown))
    assert _job_featurize(featurizer).__func__ is not featurizer.featurize.__func__
    monkeypatch.setattr(stock.InferenceMSAFeaturizer, "make_msa_feature", lambda new_api: {})
    assert _job_featurize(featurizer) == featurizer.featurize


def test_click_integration(tmp_path, monkeypatch):
    """Run stock Click + job construction. Substitute only GPU and heavy worker."""
    import json

    import ode_portable
    from ode_portable.entry import predict
    from runner import batch_inference as batch

    from a800.native.runtime.request import Request

    path = tmp_path / "job.json"
    (tmp_path / "both.a3m").write_text(">q\nAGGS\n")
    protein = {
        "id": ["A"],
        "sequence": "AGGS",
        "count": 1,
        "pairedMsaPath": "both.a3m",
        "unpairedMsaPath": "both.a3m",
    }
    path.write_text(
        json.dumps([{"name": "check", "sequences": [{"proteinChain": protein}]}])
    )
    request = Request.read(path)
    ck = tmp_path / "placeholder.pt"
    ck.touch()
    captured = []

    class Worker:
        def __init__(self, cfg):
            self.config = cfg
            self.load_checkpoint()

        def load_checkpoint(self):
            self.model = model_fixture()
            stack = self.model.pairformer_stack
            source = stack.blocks[0]
            for _ in range(47):
                stack.blocks.append(
                    deepcopy(source, {id(p): p for p in source.parameters()})
                )
            stack.n_blocks = 48

        def run_jobs(self, jobs):
            assert len(jobs) == 1
            assert self.config.device == "cuda" and self.config.dtype == "bf16"
            assert (
                self.config.model.N_cycle == 10
                and self.config.sample_diffusion.N_step == 25
            )
            assert self.config.sample_diffusion.N_sample == 5
            for seed in self.config.seeds:
                self.predict_job(jobs[0], seed)

        @torch.no_grad()
        def predict_job(self, job, seed):
            captured.append((job["name"], seed))
            inputs = {
                "x": torch.randn(2, 512),
                "token_bonds": torch.zeros(2, 2),
                "relp": torch.randn(2, 2, 512),
            }
            self.model.get_pairformer_output(inputs, N_cycle=10)

    # Supply the CPU oracle before predict imports the Triton backend.
    monkeypatch.setattr(ode_portable, "kernels", Math, raising=False)
    monkeypatch.setattr(batch, "InferenceRunner", Worker)
    monkeypatch.setenv("OPENDDE_KERNEL", "1")
    monkeypatch.setenv("OPEN_DDE_KERNEL_CACHE_DIR", "legacy")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    result = predict(
        request,
        ck,
        tmp_path / "out",
        SimpleNamespace(attn_compression=False, early_stop=False),
        100,
    )
    assert captured == [("check", 101), ("check", 102)]
    assert [r["heads"] for r in result] == [[1536] * 10] * 2
    assert batch.InferenceRunner is Worker


def test_public_v2_low_memory_scope(monkeypatch):
    """The original OpenDDE consumer now installs and restores every CP hook."""
    from runner import inference
    from opendde.model.modules.confidence import ConfidenceHead
    from opendde_kernel.integrations import opendde_native, opendde_capacity
    from opendde_kernel.integrations._capacity import v040_dead_trunk_features

    env = dict(opendde_native.CP_DEFAULTS, LIFERNEL_CP_SIZE="2",
               LIFERNEL_INFERENCE_BACKEND="opendde_kernel", OPENDDE_KERNEL_MEMORY_MODE="low_memory")
    env.update(opendde_native._public_cp_overrides(env))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runner = inference.InferenceRunner
    original = (runner.predict, inference.to_device, ConfidenceHead.memory_efficient_forward)
    with opendde_capacity.capacity_context():
        assert runner.predict is not original[0]
        assert inference.to_device is not original[1]
        assert ConfidenceHead.memory_efficient_forward is not original[2]
    assert (runner.predict, inference.to_device, ConfidenceHead.memory_efficient_forward) == original
    monkeypatch.setattr(inference, "to_device", lambda *args: None)
    with pytest.raises(ValueError, match="device copier"):
        v040_dead_trunk_features.install(runner, torch)
