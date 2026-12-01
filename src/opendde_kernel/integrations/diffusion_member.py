"""Reversible accelerated diffusion member behind the unchanged model ABI.

The source sampler, conditioning cache and CP sample partition remain owners
of their respective work. Unsupported BioIR calls keep its explicit fallback.
"""
import random
import numpy as np


class BioIRDiffusionBinding:
    def __init__(self, model, torch, *, install=None, release=None, report=None):
        if install is None:
            from .opendde_bioir_modules import (
                install_diffusion_delegate, release_diffusion_delegate, bioir_module_report)
            install, release, report = install_diffusion_delegate, release_diffusion_delegate, bioir_module_report
        module = model.diffusion_module
        if hasattr(module, "_lifernel_bioir_diffusion_delegate_v1"):
            raise RuntimeError("diffusion member cannot replace an existing BioIR delegate")
        original = module.forward
        py_state, np_state = random.getstate(), np.random.get_state()
        cpu_state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        try:
            installed, returned = install(root_model=model, module=module, site="diffusion_module")
            if not installed or returned != original or module.forward == original:
                raise RuntimeError("diffusion member did not install the existing strict delegate")
        except BaseException:
            module.forward = original
            release(module)
            raise
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu_state)
            if cuda_states:
                torch.cuda.set_rng_state_all(cuda_states)
        after_np = np.random.get_state()
        after_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        self.rng_restored = (random.getstate() == py_state
            and after_np[0] == np_state[0] and np.array_equal(after_np[1], np_state[1])
            and after_np[2:] == np_state[2:] and bool(torch.equal(torch.get_rng_state(), cpu_state))
            and len(after_cuda) == len(cuda_states)
            and all(bool(torch.equal(a, b)) for a, b in zip(after_cuda, cuda_states)))
        if not self.rng_restored:
            module.forward = original
            release(module)
            raise RuntimeError("diffusion member changed RNG context")
        self.model, self.module, self.original = model, module, original
        self.installed, self.release, self.report_fn = module.forward, release, report
        self.rollout_releases = 0

    def report(self):
        rows = [r for r in self.report_fn(self.model) if r["site"] == "diffusion_module"]
        if len(rows) != 1:
            raise RuntimeError("diffusion member has no unique execution status")
        return dict(rng_restored=self.rng_restored, rollout_releases=self.rollout_releases, status=rows[0])

    def release_rollout(self):
        if self.module.forward is not self.installed:
            raise RuntimeError("diffusion member ownership changed")
        cache = getattr(self.module, "_lifernel_bioir_diffusion_atom_cache_v1", None)
        if not isinstance(cache, dict):
            raise RuntimeError("diffusion member has no owned rollout cache")
        # Same lifetime boundary as the existing BioIR root-forward release,
        # moved before confidence. Never discard delegate weights or metadata.
        cache["key"] = None
        cache["value"] = None
        cache.pop("inputs", None)
        self.module.__dict__.pop('_lifernel_cp_sharded_token_bias_v1',None)
        self.rollout_releases += 1

    def restore(self):
        if self.module.forward is not self.installed:
            raise RuntimeError("diffusion member ownership changed")
        self.module.forward = self.original
        self.release(self.module)
