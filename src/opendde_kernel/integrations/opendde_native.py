"""Optional integration for OpenDDE's inference command.

Entered before job scheduling/model construction. Import is CPU/CUDA lazy;
only a missing optional package is handled by the consumer. Runtime failures
propagate, and only resources created by this context are released.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
import importlib.util
import inspect
import json
import os
from pathlib import Path
import warnings
from types import FunctionType

_ACTIVE = ContextVar('opendde_native_kernel_context', default=False)
CP_DEFAULTS = {
    'LIFERNEL_CP_INFERENCE_PROFILE': 'portable-v3',
    'LIFERNEL_CP_STRICT_STARTUP': '1',
    'LIFERNEL_CP_FULL_KEY_ATTENTION': '1',
    'LIFERNEL_CP_LOCAL_ACCELERATION': '1',
    'LIFERNEL_CP_EXACT_PROJECTION_WAVE': '4',
    'LIFERNEL_BIOIR_ROW_PIPELINE_ROWS': '64',
    'LIFERNEL_CP_STREAM_DIFFUSION_BIAS': '1',
    'FOLDCP_FAST_BF16_CHANNEL_PROJECTION': '0',
    'LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES': '0',
}

ROW_OWNED_CP_DEFAULTS = {
    'LIFERNEL_CP_DIFFUSION_QUERY_SHARD': '1',
    'LIFERNEL_CP_SHARDED_DIFFUSION_BIAS_MIN_BYTES': '0',
    'LIFERNEL_CP_OWNED_DIFFUSION_PAIR': '1',
    'LIFERNEL_CP_REUSE_REFINER_STACK_INPUT': '1',
    'LIFERNEL_CP_RELEASE_REFINER_INPUT_AFTER_SHARD': '1',
    'LIFERNEL_CP_STRUCTURAL_SINGLE_ROWS': '1',
    'LIFERNEL_CP_OWNED_TRUNK_ROWS': '1',
    'LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY': '1',
    'LIFERNEL_CP_TRIMUL_CHANNEL_WAVE': '32',
    'LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES': '1',
    'LIFERNEL_CP_OFFLOAD_RESIDUE_AROUND_REFINER': '1',
    'LIFERNEL_CP_CONFIDENCE_HEAD_ROWS': '32',
    'LIFERNEL_CP_CONFIDENCE_OUTPUT_OFFLOAD': '1',
}


def _bioir_available() -> bool:
    try:
        return importlib.util.find_spec('bionemo_ir') is not None
    except (ImportError, ValueError):
        return False


def _default_cp_profile(environ) -> str:
    explicit = environ.get('LIFERNEL_CP_INFERENCE_PROFILE')
    if explicit is not None:
        return explicit
    return 'portable-v3' if _bioir_available() else 'portable-v2'


def _public_cp_overrides(environ) -> dict[str, str]:
    """Translate user-facing OPENDDE_KERNEL_* switches into internal CP keys."""
    memory_mode = environ.get('OPENDDE_KERNEL_MEMORY_MODE', 'default').strip().lower()
    if memory_mode not in ('default', 'low_memory'):
        raise ValueError('OPENDDE_KERNEL_MEMORY_MODE must be default or low_memory')
    numeric_mode = environ.get('OPENDDE_KERNEL_NUMERIC_MODE', 'fast').strip().lower()
    if numeric_mode not in ('fast', 'compat'):
        raise ValueError('OPENDDE_KERNEL_NUMERIC_MODE must be fast or compat')

    overrides: dict[str, str] = {}
    if memory_mode == 'low_memory' or numeric_mode == 'compat':
        overrides.update(ROW_OWNED_CP_DEFAULTS)
    if numeric_mode == 'compat':
        overrides['LIFERNEL_CP_LOCAL_ACCELERATION'] = '1'
        overrides['LIFERNEL_CP_SOURCE_TRUNK_PAIR'] = '1'
    return overrides


def settings(environ):
    switch = environ.get('OPENDDE_KERNEL', 'auto').lower()
    if switch not in ('auto', '0', '1'):
        raise ValueError('OPENDDE_KERNEL must be auto, 0 or 1')
    if switch == '0':
        return None
    world = int(environ.get('WORLD_SIZE', '1'))
    public_cp = environ.get('OPENDDE_KERNEL_CP_SIZE')
    legacy_cp = environ.get('LIFERNEL_CP_SIZE')
    if public_cp is not None and legacy_cp is not None and int(public_cp) != int(legacy_cp):
        raise ValueError('OPENDDE_KERNEL_CP_SIZE conflicts with LIFERNEL_CP_SIZE')
    cp = int(public_cp or legacy_cp or world)
    if cp < 1 or world < 1 or cp != world:
        raise ValueError('native integration currently requires one CP group: CP_SIZE == WORLD_SIZE >= 1')
    public_backend = environ.get('OPENDDE_KERNEL_BACKEND')
    legacy_backend = environ.get('LIFERNEL_INFERENCE_BACKEND')
    if public_backend is not None and legacy_backend is not None and public_backend != legacy_backend:
        raise ValueError('OPENDDE_KERNEL_BACKEND conflicts with LIFERNEL_INFERENCE_BACKEND')
    backend = public_backend or legacy_backend or 'opendde_kernel'
    if backend not in ('opendde_kernel', 'torch', 'cueq', 'bioir'):
        raise ValueError('unsupported inference backend')
    public_overrides = _public_cp_overrides(environ)
    if backend == 'opendde_kernel' and cp > 1:
        effective = dict(public_overrides)
        effective.update(environ)
        from .cp_source_main_pair import validate_trunk_request
        validate_trunk_request(
            effective, local_acceleration_default=CP_DEFAULTS['LIFERNEL_CP_LOCAL_ACCELERATION']
        )
    return switch, cp, backend


def _supported(runner_class):
    """Recognize the runner hooks we use, not the revision of their source file."""
    if (getattr(runner_class, '__module__', None) != 'runner.inference'
            or getattr(runner_class, '__name__', None) != 'InferenceRunner'):
        return False
    # Future incompatible protocols can decline integration explicitly.
    if getattr(runner_class, 'OPENDDE_KERNEL_RUNNER_API', 1) != 1:
        return False
    for method, params in (('__init__', ('self', 'configs')),
                           ('predict', ('self', 'data')),
                           ('load_checkpoint', ('self',)),
                           ('predict_job', ('self', 'job', 'seed'))):
        try:
            signature = inspect.signature(getattr(runner_class, method))
            signature.bind(*([None] * len(params)))
        except (AttributeError, TypeError, ValueError):
            return False
        if tuple(signature.parameters)[:len(params)] != params:
            return False
    predict = runner_class.predict
    try:
        implementation = inspect.unwrap(predict)
    except ValueError:
        return False
    return (isinstance(implementation, FunctionType) and predict is not implementation
            and 'update_inference_configs' in implementation.__code__.co_names
            and callable(implementation.__globals__.get('update_inference_configs')))


@contextmanager
def _environment(values):
    # Existing adapter setup may add environment keys. Restore the complete
    # CLI environment after exit, including failure during model construction.
    previous = dict(os.environ)
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


def _report(status, **values):
    print('OPENDDE_KERNEL_INTEGRATION='+json.dumps(dict(status=status, **values), sort_keys=True), flush=True)


def _reference_bf16(configs, n_token):
    """The single-device BF16 policy used by the pre-CP inference runner."""
    configs.skip_amp.sample_diffusion = False
    configs.skip_amp.confidence_head = False
    return configs


def _p1_predict_with_reference_amp(predict, no_grad):
    # This is called only after _supported verifies the runner interface. Bind
    # the reference policy to this method, never change the consumer's module
    # globals (Torch controls and other runners must retain their own policy).
    fn = inspect.unwrap(predict)
    if 'update_inference_configs' not in fn.__code__.co_names or predict is fn:
        raise RuntimeError('Unrecognized native single-GPU prediction contract')
    scoped = FunctionType(fn.__code__, dict(fn.__globals__, update_inference_configs=_reference_bf16),
                          fn.__name__, fn.__defaults__, fn.__closure__)
    scoped.__kwdefaults__ = fn.__kwdefaults__
    return no_grad()(scoped)


@contextmanager
def opendde_inference_context(configs):
    selected = settings(os.environ)
    if selected is None:
        _report('disabled')
        yield
        return
    if _ACTIVE.get():
        yield
        return
    from runner.inference import InferenceRunner
    switch, cp, backend = selected
    public_overrides = _public_cp_overrides(os.environ)
    source_trunk = (backend == 'opendde_kernel' and cp > 1
                    and (os.environ.get('LIFERNEL_CP_SOURCE_TRUNK_PAIR') == '1'
                         or public_overrides.get('LIFERNEL_CP_SOURCE_TRUNK_PAIR') == '1'))
    # Existing optional wrapper launchers own their setup; do not double-wrap.
    if any(hasattr(InferenceRunner, key) for key in ('_lifernel_original_init', '_lifernel_original_init_model')):
        if source_trunk:
            raise RuntimeError(
                'LIFERNEL_CP_SOURCE_TRUNK_PAIR=1 requires the native inference entry '
                'without an existing kernel launcher'
            )
        _report('existing_kernel_launcher')
        yield
        return
    if not _supported(InferenceRunner):
        message = 'Unsupported OpenDDE inference runner interface: this consumer differs'
        if switch == '1' or source_trunk:
            raise RuntimeError(message)
        warnings.warn(message+'; using original OpenDDE', RuntimeWarning, stacklevel=2)
        _report('consumer_mismatch')
        yield
        return
    # Input validation can enter this context before a full device config exists.
    if getattr(configs, 'device', None) is None:
        if switch == '1' or source_trunk:
            raise RuntimeError('OpenDDE-Kernel requires a device setting for inference')
        _report('incomplete_config')
        yield
        return
    import torch
    device = str(configs.device)
    if device == 'cpu' or not torch.cuda.is_available():
        if source_trunk:
            raise RuntimeError('LIFERNEL_CP_SOURCE_TRUNK_PAIR=1 requires CUDA inference')
        _report('original_cpu')
        yield
        return
    from opendde_kernel.integrations import opendde_runner as runner
    from opendde_kernel.integrations.cp_inference_policy import candidate_context
    from opendde_kernel.integrations.cp_startup import cp_startup_context
    from opendde_kernel.integrations.opendde_capacity import capacity_context

    values = dict(LIFERNEL_INFERENCE_BACKEND=backend, LIFERNEL_CP_SIZE=str(cp))
    selected_cp_profile = None
    if cp > 1 and backend == 'opendde_kernel':
        selected_cp_profile = _default_cp_profile(os.environ)
        cp_defaults = dict(CP_DEFAULTS, LIFERNEL_CP_INFERENCE_PROFILE=selected_cp_profile)
        cp_defaults.update(public_overrides)
        values.update({k: os.environ.get(k, v) for k, v in cp_defaults.items()})
    if backend == 'opendde_kernel':
        values.update({k: os.environ.get(k, v) for k, v in dict(
            LIFERNEL_COMPONENT_PROFILE='pairformer', LIFERNEL_FALLBACK_BACKEND='cueq',
            LIFERNEL_FLASHPAIRFORMER='1', LIFERNEL_TUNE='cache', LIFERNEL_FP8='0',
            LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION='1').items()})

        # The capability probe also checks the default forward engine when
        # no explicit save_backward_state was requested. Keep both selectors
        # on the same provider for this inference context only.
        if not _bioir_available():
            values['LIFERNEL_TRAINING_FORWARD_ENGINE'] = os.environ.get(
                'LIFERNEL_TRAINING_FORWARD_ENGINE',
                os.environ.get('LIFERNEL_INFERENCE_FORWARD_ENGINE', 'two-pass'),
            )

    with ExitStack() as stack:
        token = _ACTIVE.set(True)
        stack.callback(_ACTIVE.reset, token)
        stack.enter_context(_environment(values))
        if cp == 1:
            from opendde_kernel.integrations.converged_policy import choose_plan
            from opendde_kernel.integrations import converged_runner as single
            index = torch.device(device).index if device not in ('auto', 'cuda') else 0
            index = 0 if index is None else index
            plan = choose_plan(backend=backend, cc=tuple(torch.cuda.get_device_capability(index)),
                devices=1, world_size=1, cp_size=1, dtype=str(configs.dtype),
                samples=int(configs.sample_diffusion.N_sample), seed=None, fixture_sha=None,
                enable_startup_threads=True, fp8=values.get('LIFERNEL_FP8', '0') != '0',
                experimental_fixture_profiles=False)
            os.environ['LIFERNEL_INFERENCE_BACKEND'] = plan.backend
            if backend == 'opendde_kernel' and str(configs.dtype) == 'bf16':
                stack.enter_context(single._restore_attributes(InferenceRunner, ('predict',)))
                InferenceRunner.predict = _p1_predict_with_reference_amp(InferenceRunner.predict, torch.no_grad)
                _report('p1_reference_amp', diffusion_autocast=True, confidence_autocast=True)
            if (backend == 'opendde_kernel' and getattr(configs, 'load_strict', False)
                    and not single._has_native_startup(InferenceRunner)):
                stack.enter_context(single._restore_attributes(InferenceRunner, single._STARTUP_ATTRS))
                installed = single._install_startup(InferenceRunner)
                _report('p1_checkpoint_initialization', strict_shortcut=installed)
            plan_token = single._PLAN.set(plan)
            stack.callback(single._PLAN.reset, plan_token)
            _report('selected', cp=cp, plan=asdict(plan))
        else:
            _report('selected', cp=cp, backend=backend,
                    profile=selected_cp_profile if backend == 'opendde_kernel' else 'control')
        stack.enter_context(candidate_context())
        runner.configure_opendde_environment('inference')
        from opendde_kernel.native_preflight import validate_selected_native_runtime
        validate_selected_native_runtime('inference')
        from opendde.utils.distributed import DIST_WRAPPER
        old_coordinates = (DIST_WRAPPER.rank, DIST_WRAPPER.world_size)
        stack.callback(setattr, DIST_WRAPPER, 'world_size', old_coordinates[1])
        stack.callback(setattr, DIST_WRAPPER, 'rank', old_coordinates[0])
        owned = runner._initialize_nocp_inference_process_group()
        stack.callback(runner._close_owned_nocp_inference_process_group, owned)
        # CLI args have already been parsed. Modify only the non-owner scratch
        # destination, not sys.argv; restore the caller's configuration on exit.
        rank = int(os.environ.get('RANK', '0'))
        if cp > 1 and rank % cp:
            output = configs.dump_dir
            configs.dump_dir = str(Path(output)/'.lifernel_cp_scratch'/f'rank{rank}')
            stack.callback(setattr, configs, 'dump_dir', output)
        startup = stack.enter_context(cp_startup_context())
        runner.install_runner_hook()
        if startup is not None:
            startup.bind_runner_hook()
        else:
            stack.callback(runner.uninstall_runner_hook)
        stack.enter_context(capacity_context())
        yield
