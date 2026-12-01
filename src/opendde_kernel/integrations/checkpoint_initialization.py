"""Experimental strict-checkpoint startup optimization, disabled unless installed.

Only expensive temporary SciPy truncated-normal *parameter initialization* is
skipped. The same NumPy random draws are consumed; Torch initialization, final
checkpoint weights and inference arithmetic are not replaced. Never use this
for training, partial checkpoints, or models that need random initial weights.
Each supported consumer still requires full state/RNG and E2E acceptance.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

_ACTIVE = ContextVar('opendde_strict_checkpoint_initialization', default=None)
_LOCK = threading.RLock()
_STARTUP_LOCK = threading.Lock()
_RUNNER_SOURCE_SHA256 = '4d3d3b00cba6eb14670d51763fdc73386f2155446e9ea961be96658a095b1ed2'


class StartupThreadPolicyError(RuntimeError):
    """The explicitly owned startup thread-policy contract is not supported."""


def _validate_startup_runner(runner_class, original_init):
    """Bind the optional policy to the reviewed, unwrapped consumer API."""
    import hashlib
    import inspect
    import sys
    from pathlib import Path

    module = sys.modules.get('runner.inference')
    load = getattr(runner_class, 'load_checkpoint', None)
    if (module is None or getattr(module, 'InferenceRunner', None) is not runner_class
            or runner_class.__module__ != 'runner.inference'
            or runner_class.__name__ != 'InferenceRunner'):
        raise StartupThreadPolicyError('Unrecognized startup runner')
    for function, name in ((original_init, '__init__'), (load, 'load_checkpoint')):
        if (not inspect.isfunction(function)
                or function.__module__ != 'runner.inference'
                or function.__qualname__ != 'InferenceRunner.' + name
                or function.__code__.co_name != name
                or function.__globals__ is not vars(module)):
            raise StartupThreadPolicyError('Unrecognized startup runner/load callable')
        path = Path(function.__code__.co_filename)
        if (path.is_symlink() or not path.is_file()
                or path.resolve() != Path(module.__file__).resolve()
                or hashlib.sha256(path.read_bytes()).hexdigest() != _RUNNER_SOURCE_SHA256):
            raise StartupThreadPolicyError('Unrecognized startup consumer source')


def _validate_startup_owner():
    # Necessary conservative checks, NOT proof of native-thread isolation.
    # exclusive_startup=True is the caller's dedicated fresh-process contract.
    if threading.current_thread() is not threading.main_thread() or threading.active_count() != 1:
        raise StartupThreadPolicyError('Startup thread policy requires an exclusively owned main-thread startup')


class _StartupThreadLease:
    def __init__(self, torch, requested):
        self.torch = torch
        self.requested = requested
        self.previous = torch.get_num_threads()
        self.started = False
        self.restore_attempted = False
        self.restored = False
        self.restore_error = None
        self.receipt = dict(previous=self.previous, requested=requested,
                            scope='runner pre-checkpoint startup (including device/cache setup and model.to)',
                            exclusive_startup_declared=True, setter_calls=[], restored_before_load=False)

    def start(self):
        if self.torch.get_num_threads() != self.previous:
            raise StartupThreadPolicyError('Thread setting changed before startup ownership began')
        self.started = True
        if self.requested != self.previous:
            self.receipt['setter_calls'].append(self.requested)
            self.torch.set_num_threads(self.requested)
        if self.torch.get_num_threads() != self.requested:
            raise StartupThreadPolicyError('Requested startup thread count was not applied')

    def restore(self):
        if self.restored or not self.started:
            return
        if self.restore_attempted:
            raise self.restore_error
        self.restore_attempted = True
        try:
            actual = self.torch.get_num_threads()
            if actual not in (self.requested, self.previous):
                raise StartupThreadPolicyError('External thread-setting conflict; refusing to overwrite it')
            if actual != self.previous:
                self.receipt['setter_calls'].append(self.previous)
                self.torch.set_num_threads(self.previous)
            if self.torch.get_num_threads() != self.previous:
                raise StartupThreadPolicyError('Startup thread-count restoration failed')
            self.restored = True
        except BaseException as error:
            self.restore_error = error
            self.receipt['restore_error_type'] = type(error).__name__
            raise


@contextmanager
def _startup_thread_lease(requested):
    if not _STARTUP_LOCK.acquire(blocking=False):
        raise StartupThreadPolicyError('Reentrant or concurrent startup thread-policy ownership')
    lease = None
    primary = None
    try:
        import torch

        lease = _StartupThreadLease(torch, requested)
        yield lease
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if lease is not None:
                lease.restore()
        except BaseException as cleanup:
            if primary is None:
                raise
            # Never replace a consumer exception with a cleanup exception.
            if cleanup is not primary:
                try:
                    primary._opendde_startup_cleanup_error = cleanup
                    add_note = getattr(primary, 'add_note', None)
                    if callable(add_note):
                        add_note('Startup thread cleanup failed: ' + type(cleanup).__name__)
                except BaseException:
                    pass  # Even an unusual exception annotation cannot mask it.
        finally:
            _STARTUP_LOCK.release()


@dataclass
class InitializationReceipt:
    calls: int = 0
    elements: int = 0
    checkpoint_restored: bool = False


def _rng_states_equal(a, b):
    import numpy as np

    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def _validate_scipy_uniform_contract():
    """Fail closed if this SciPy sampler consumes a different RNG stream."""
    import numpy as np
    from scipy.stats import truncnorm

    for size in (1, 17, 257):
        reference = np.random.RandomState(7123)
        candidate = np.random.RandomState(7123)
        truncnorm.rvs(a=-2, b=2, loc=0, scale=.125, size=size, random_state=reference)
        left = size
        while left:
            count = min(left, 31)
            candidate.uniform(size=count)
            left -= count
        if not _rng_states_equal(reference.get_state(), candidate.get_state()):
            raise RuntimeError('SciPy truncated-normal RNG contract is not supported')


@contextmanager
def strict_checkpoint_initialization(*, strict: bool, training: bool = False):
    """Guard only an inference constructor followed by a successful strict load.

    Caller sets ``receipt.checkpoint_restored`` only after the actual strict
    checkpoint load succeeds. The context refuses normal exit without it.
    Nonparticipating threads call the original initializer, not the shortcut.
    """
    if not strict or training:
        raise ValueError('Fast initialization requires strict inference checkpoint loading')
    import numpy as np
    import torch
    from opendde.model.modules import primitives
    from opendde.model.triangular import layers

    _validate_scipy_uniform_contract()
    with _LOCK:
        original = layers.trunc_normal_init_
        if primitives.trunc_normal_init_ is not original:
            raise RuntimeError('Unexpected consumer initializer alias; refusing patch')
        receipt = InitializationReceipt()

        @wraps(original)
        def initializer(weights, scale=1.0, fan='fan_in'):
            active = _ACTIVE.get()
            if active is not receipt or receipt.checkpoint_restored:
                return original(weights, scale=scale, fan=fan)
            # Keep the original shape/fan validation before consuming randomness.
            layers._calculate_fan(weights.shape, fan)
            if (weights.ndim != 2 or scale not in (1.0, 2.0)
                    or weights.device.type != 'cpu' or weights.dtype is not torch.float32):
                return original(weights, scale=scale, fan=fan)
            elements = weights.numel()
            left = elements
            while left:
                count = min(left, 1 << 20)
                np.random.uniform(size=count)
                left -= count
            with torch.no_grad():
                weights.zero_()
            receipt.calls += 1
            receipt.elements += elements

        layers.trunc_normal_init_ = initializer
        primitives.trunc_normal_init_ = initializer
        token = _ACTIVE.set(receipt)
        try:
            yield receipt
            if not receipt.checkpoint_restored:
                raise RuntimeError('Fast-initialized model has not restored a strict checkpoint')
        finally:
            _ACTIVE.reset(token)
            if layers.trunc_normal_init_ is initializer:
                layers.trunc_normal_init_ = original
            if primitives.trunc_normal_init_ is initializer:
                primitives.trunc_normal_init_ = original


def install_strict_checkpoint_runner(runner_class, *, startup_num_threads=None, exclusive_startup=False):
    """Explicit opt-in for the reviewed InferenceRunner load contract only.

    No default enable() policy changes. Full RNG/parameter/buffer diagnostics
    must precede timing qualification for each actual consumer/version.

    The optional CPU intra-op policy is default-OFF. ``exclusive_startup=True``
    declares a dedicated fresh-process startup owned by the caller, not a
    thread-local lease: Python thread counts and this package's lock cannot
    isolate unrelated native Torch/OpenMP/MKL work. The affected region includes
    device/cache setup and model.to(), not only CPU construction. The saved count
    is restored before the original checkpoint loader is called. Normal E2E
    qualification is required separately from CPU constructor controls.
    Configure the optional policy once, before enable() or other runner hooks;
    reinstalling after another owner replaces the constructor is unsupported.
    """
    if not isinstance(exclusive_startup, bool):
        raise ValueError('exclusive_startup must be bool')
    if startup_num_threads is not None:
        if (isinstance(startup_num_threads, bool) or not isinstance(startup_num_threads, int)
                or startup_num_threads <= 0):
            raise ValueError('startup_num_threads must be a positive integer, not bool')
        if not exclusive_startup:
            raise StartupThreadPolicyError('Startup thread policy requires explicit exclusive_startup ownership')
    elif exclusive_startup:
        raise ValueError('exclusive_startup requires startup_num_threads')
    policy = (startup_num_threads, exclusive_startup)
    if getattr(runner_class, '_opendde_strict_init_installed', False):
        if getattr(runner_class, '_opendde_strict_init_policy', None) != policy:
            raise StartupThreadPolicyError('Conflicting or legacy-unknown strict initialization policy')
        if startup_num_threads is not None and '_opendde_strict_init_installed' not in vars(runner_class):
            raise StartupThreadPolicyError('Unrecognized inherited startup runner policy')
        if startup_num_threads is not None and runner_class.__init__ is not vars(runner_class).get('_opendde_strict_init_wrapper'):
            raise StartupThreadPolicyError('Startup constructor wrapper ownership changed; configure before other hooks')
        return
    original_init = runner_class.__init__
    if startup_num_threads is not None:
        _validate_startup_owner()
        _validate_startup_runner(runner_class, original_init)

    @wraps(original_init)
    def initialize(self, configs, *args, **kwargs):
        if not bool(configs.load_strict) or hasattr(configs, 'train_noise_sampler'):
            if startup_num_threads is not None:
                raise StartupThreadPolicyError('Startup thread policy requires strict inference checkpoint loading')
            return original_init(self, configs, *args, **kwargs)
        if startup_num_threads is not None:
            _validate_startup_runner(runner_class, original_init)
            _validate_startup_owner()
        original_load = self.load_checkpoint
        if startup_num_threads is not None and (
                getattr(original_load, '__self__', None) is not self
                or getattr(original_load, '__func__', None) is not runner_class.load_checkpoint):
            raise StartupThreadPolicyError('Unrecognized instance checkpoint loader')
        previous = self.__dict__.get('load_checkpoint')
        scope = (_startup_thread_lease(startup_num_threads)
                 if startup_num_threads is not None else nullcontext(None))
        with scope as lease:
            with strict_checkpoint_initialization(strict=True) as receipt:
                def load_and_confirm(*load_args, **load_kwargs):
                    if lease is not None:
                        lease.restore()
                        lease.receipt['restored_before_load'] = True
                    result = original_load(*load_args, **load_kwargs)
                    receipt.checkpoint_restored = True
                    return result

                self.load_checkpoint = load_and_confirm
                try:
                    if lease is not None:
                        lease.start()
                    result = original_init(self, configs, *args, **kwargs)
                finally:
                    if previous is None:
                        self.__dict__.pop('load_checkpoint', None)
                    else:
                        self.load_checkpoint = previous
        self._opendde_initialization_receipt = receipt
        if lease is not None:
            self._opendde_startup_thread_receipt = lease.receipt
        return result

    runner_class.__init__ = initialize
    runner_class._opendde_strict_init_installed = True
    runner_class._opendde_strict_init_policy = policy
    if startup_num_threads is not None:
        runner_class._opendde_strict_init_wrapper = initialize
