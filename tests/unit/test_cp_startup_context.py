from contextlib import contextmanager
import os
from types import ModuleType
from unittest.mock import patch

import pytest

from opendde_kernel.integrations import cp_startup
from opendde_kernel.integrations.checkpoint_initialization import StartupThreadPolicyError


@pytest.mark.parametrize("env",[{}, {"LIFERNEL_CP_STRICT_STARTUP":"1","LIFERNEL_CP_SIZE":"1"}])
def test_default_and_cp1_leave_everything_untouched(env):
    with patch.dict(os.environ,env,clear=True),patch.object(cp_startup,"_StartupBinding",side_effect=AssertionError("installed")):
        with cp_startup.cp_startup_context() as binding:assert binding is None


@pytest.mark.parametrize("change",[{"LIFERNEL_CP_STRICT_STARTUP":"yes"},{"LIFERNEL_CP_SIZE":"0"},
                                  {"LIFERNEL_INFERENCE_BACKEND":"bioir"},{"WORLD_SIZE":"4"}])
def test_conflicting_contracts_fail_before_install(change):
    env=dict(LIFERNEL_CP_STRICT_STARTUP="1",LIFERNEL_CP_SIZE="2",LIFERNEL_INFERENCE_BACKEND="opendde_kernel")
    env.update(change)
    with patch.dict(os.environ,env,clear=True),pytest.raises(ValueError):
        with cp_startup.cp_startup_context():pass


@contextmanager
def consumer():
    inference=ModuleType("runner.inference")
    inference.InferenceRunner=type("InferenceRunner",(),{})
    runner=ModuleType("runner");runner.inference=inference
    with patch.dict("sys.modules",{"runner":runner,"runner.inference":inference}), \
         patch.dict(os.environ,dict(LIFERNEL_CP_STRICT_STARTUP="1",LIFERNEL_CP_SIZE="3",
                                   LIFERNEL_INFERENCE_BACKEND="opendde_kernel"),clear=True):
        yield inference.InferenceRunner


def test_preflight_refusal_falls_back_once_but_started_body_fault_is_not_retried():
    with consumer(),patch.object(cp_startup,"_StartupBinding",side_effect=StartupThreadPolicyError("source")):
        with cp_startup.cp_startup_context() as binding:assert binding is None
    events=[]
    class Binding:
        def __init__(self,cls):events.append("install")
        def restore(self):events.append("restore")
    with consumer(),patch.object(cp_startup,"_StartupBinding",Binding),pytest.raises(StartupThreadPolicyError,match="body"):
        with cp_startup.cp_startup_context():raise StartupThreadPolicyError("body")
    assert events==["install","restore"]


def test_real_binding_restores_exact_constructor_attributes():
    from opendde_kernel.integrations import checkpoint_initialization
    class Runner:pass
    original=Runner.__init__
    def install(cls,**kwargs):
        assert kwargs==dict(startup_num_threads=1,exclusive_startup=True)
        cls.__init__=lambda self:None
        cls._opendde_strict_init_installed=True
        cls._opendde_strict_init_policy=(1,True)
        cls._opendde_strict_init_wrapper=cls.__init__
    with patch.object(checkpoint_initialization,"install_strict_checkpoint_runner",install):
        binding=cp_startup._StartupBinding(Runner)
        assert Runner.__init__ is not original
        binding.restore()
    assert Runner.__init__ is original and not hasattr(Runner,"_opendde_strict_init_installed")


def test_foreign_constructor_owner_is_not_overwritten():
    from opendde_kernel.integrations import checkpoint_initialization
    class Runner:pass
    def install(cls,**kwargs):cls.__init__=lambda self:None
    with patch.object(checkpoint_initialization,"install_strict_checkpoint_runner",install):
        binding=cp_startup._StartupBinding(Runner)
        replacement=lambda self:None
        Runner.__init__=replacement
        with pytest.raises(RuntimeError,match="ownership"):binding.restore()
        assert Runner.__init__ is replacement


def test_owned_runner_hook_is_uninstalled_before_constructor_restoration():
    from opendde_kernel.integrations import checkpoint_initialization,opendde_runner
    class Runner:pass
    original=Runner.__init__
    def install(cls,**kwargs):
        cls.__init__=lambda self:None
        cls._opendde_strict_init_installed=True
        cls._opendde_strict_init_policy=(1,True)
        cls._opendde_strict_init_wrapper=cls.__init__
    with patch.object(checkpoint_initialization,"install_strict_checkpoint_runner",install):
        binding=cp_startup._StartupBinding(Runner)
        Runner._lifernel_original_init=binding.wrapper
        Runner.__init__=lambda self:None
        binding.bind_runner_hook()
        def uninstall():
            Runner.__init__=Runner._lifernel_original_init
            del Runner._lifernel_original_init
        with patch.object(opendde_runner,"uninstall_runner_hook",side_effect=uninstall) as cleanup:
            binding.restore()
            cleanup.assert_called_once()
    assert Runner.__init__ is original and not hasattr(Runner,"_opendde_strict_init_installed")
