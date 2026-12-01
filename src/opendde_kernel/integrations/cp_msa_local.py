"""Opt-in local MSA members; main and refiner CP topology stay unchanged."""
from contextlib import contextmanager
from types import SimpleNamespace


class CPMSALocalControl:
    def __init__(self, torch, *, factory=None, plan=None):
        if factory is None:
            from opendde_kernel.integrations.opendde_stage2_pairformer import OpenDDENoCPLocalAdapter
            from opendde_kernel.parallel import ParallelMode, ResourcePlan
            factory = OpenDDENoCPLocalAdapter.create
            plan = ResourcePlan(ParallelMode.SINGLE, 1, None, 1, 1)
        self.torch, self.factory, self.plan = torch, factory, plan
        self.scopes = self.restored_scopes = self.calls = self.native_calls = 0
        self.patched_modules = 0
        self.row_owned_calls = 0
        self.active = False

    @contextmanager
    def context(self, model):
        if self.active or model.training:
            raise RuntimeError('MSA local control requires independent inference scope')
        parent = getattr(model, '_lifernel_nocp_pairformer_adapter', None)
        if parent is None or parent._local_adapter is not None:
            raise RuntimeError('MSA control requires the prepared CP adapter')
        msa = model.msa_module
        children = tuple(msa.modules())
        ids = {id(m) for m in children}
        saved = [(m, 'forward' in m.__dict__, m.__dict__.get('forward')) for m in children]
        local = None
        self.active = True
        self.scopes += 1
        calls = 0
        try:
            from . import cp_msa_pair_stack
            if cp_msa_pair_stack.requested():
                # The persistent CP block owns its functional kernels. A
                # CP1 subtree adapter would unwrap that forward and restore
                # replicated N*N workspaces on every rank.
                before = cp_msa_pair_stack.STATS['calls']
                yield
                observed = cp_msa_pair_stack.STATS['calls'] - before
                if observed <= 0:
                    raise RuntimeError('MSA row-owned member did not execute')
                self.row_owned_calls += observed
                return
            # Unwrap only MSA's CP auxiliary Attention before applying the
            # validated local factory. No main/refiner topology is modified.
            for module, original in parent._patched:
                if id(module) in ids:
                    module.forward = original
            local = self.factory(parent.policy, parent.trimul_policy)
            # Preserve the real MSA-qualified paths for the existing auxiliary
            # allow-list; preparing a bare subtree would lose its scope name.
            view = SimpleNamespace(msa_module=msa, training=False,
                modules=lambda:iter(children),
                named_modules=lambda:iter(('msa_module'+('.'+name if name else ''), m)
                                          for name,m in msa.named_modules()))
            with self.torch.no_grad():
                local.prepare(view, self.plan)
            installed = len(local._patched)
            if installed == 0:
                raise RuntimeError('no local MSA members installed')
            self.patched_modules = max(self.patched_modules, installed)
            original_msa = msa.forward
            def measured(*args, **kwargs):
                nonlocal calls
                if self.torch.is_grad_enabled() or msa.training:
                    raise RuntimeError('MSA member called outside inference')
                result = original_msa(*args, **kwargs)
                calls += 1
                return result
            msa.forward = measured
            yield
            native = local.triangle_attention_calls['opendde_kernel']
            if calls and native <= 0:
                raise RuntimeError('local MSA native member did not execute')
            self.calls += calls
            self.native_calls += native
        finally:
            if local is not None:
                local.restore()
            for module, had_instance, prior in reversed(saved):
                if had_instance:
                    module.forward = prior
                else:
                    module.__dict__.pop('forward', None)
            self.active = False
            self.restored_scopes += 1

    def report(self):
        if self.active or self.scopes != self.restored_scopes:
            raise RuntimeError('MSA member scope not restored')
        return dict(scopes=self.scopes,restored_scopes=self.restored_scopes,
            msa_calls=self.calls,native_attention_calls=self.native_calls,
            row_owned_block_calls=self.row_owned_calls,
            patched_modules=self.patched_modules,
            scope=('persistent_CP_rows_MSA_blocks_main_CP_unchanged' if self.row_owned_calls
                else 'existing_CP1_native_members_replicated_MSA_only_main_CP_unchanged'))
