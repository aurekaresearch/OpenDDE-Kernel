"""Opt-in, inference-only reuse of the reviewed strict-checkpoint startup.

Device kernels, model weights after strict loading, inference RNG and steady
compute policy are unchanged. Unsupported preflight contracts retain ordinary
startup; a constructor that has started is never retried.
"""
from contextlib import contextmanager
import json
import os

_ATTRIBUTES = ("__init__", "_opendde_strict_init_installed", "_opendde_strict_init_policy",
               "_opendde_strict_init_wrapper")
_MISSING = object()


def _report(status, **fields):
    print("LIFERNEL_CP_STARTUP_POLICY=" + json.dumps(dict(status=status, **fields), sort_keys=True), flush=True)


class _StartupBinding:
    def __init__(self, runner_class):
        from opendde_kernel.integrations.checkpoint_initialization import install_strict_checkpoint_runner

        self.owner = runner_class
        self.previous = {name: vars(runner_class).get(name, _MISSING) for name in _ATTRIBUTES}
        install_strict_checkpoint_runner(runner_class, startup_num_threads=1, exclusive_startup=True)
        self.wrapper = runner_class.__init__
        self.runner_hook = None

    def bind_runner_hook(self):
        if getattr(self.owner, "_lifernel_original_init", None) is not self.wrapper:
            raise RuntimeError("CP startup did not become the owned runner constructor")
        self.runner_hook = self.owner.__init__

    def restore(self):
        cls = self.owner
        if self.runner_hook is not None:
            if (cls.__init__ is not self.runner_hook
                    or getattr(cls, "_lifernel_original_init", None) is not self.wrapper):
                raise RuntimeError("CP startup runner hook ownership changed")
            from opendde_kernel.integrations.opendde_runner import uninstall_runner_hook

            uninstall_runner_hook()
        if cls.__init__ is not self.wrapper:
            raise RuntimeError("CP startup constructor ownership changed")
        for name, previous in self.previous.items():
            if previous is _MISSING:
                if name in vars(cls):
                    delattr(cls, name)
            else:
                setattr(cls, name, previous)


@contextmanager
def cp_startup_context():
    """Yield a fresh-process binding, or None without altering normal startup.

This optional CLI policy is distinct from the operator dispatch policy. Its
thread lease is process-wide, requiring the existing exclusively owned fresh
worker contract. Previous settings are restored before checkpoint loading.
"""
    requested = os.environ.get("LIFERNEL_CP_STRICT_STARTUP", "0")
    if requested not in {"0", "1"}:
        raise ValueError("LIFERNEL_CP_STRICT_STARTUP must be 0 or 1")
    if requested == "0":
        yield None
        return
    cp = int(os.environ.get("LIFERNEL_CP_SIZE", "1"))
    if cp < 1:
        raise ValueError("CP size must be positive")
    if cp == 1:
        # CP1's converged entry already owns its qualified startup selection.
        yield None
        return
    if (os.environ.get("LIFERNEL_INFERENCE_BACKEND") != "opendde_kernel"
            or int(os.environ.get("WORLD_SIZE", str(cp))) != cp):
        raise ValueError("CP strict startup requires own inference and one CP group (DP1)")
    from runner.inference import InferenceRunner
    from opendde_kernel.integrations.checkpoint_initialization import StartupThreadPolicyError

    if any(hasattr(InferenceRunner, name) for name in (
            "init_model", "_lifernel_original_init", "_lifernel_original_init_model",
            "_opendde_strict_init_installed")):
        _report("declined", reason="runner_already_owned_or_unsupported")
        yield None
        return
    try:
        binding = _StartupBinding(InferenceRunner)
    except StartupThreadPolicyError:
        # Preflight only. Do not catch constructor/load failures around yield.
        _report("declined", reason="strict_startup_preflight_unsupported")
        yield None
        return
    _report("installed", cp=cp, startup_threads=1, strict_checkpoint=True,
            scope="fresh_worker_pre_checkpoint_only")
    try:
        yield binding
    finally:
        binding.restore()
        _report("restored", cp=cp)
