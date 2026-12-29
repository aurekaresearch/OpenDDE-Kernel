import os
from types import SimpleNamespace

import pytest

from opendde_kernel.integrations import opendde_native as native


@pytest.mark.parametrize('p', [1, 2, 3, 4, 8])
def test_original_torchrun_size_selects_one_cp_group(p):
    assert native.settings({'WORLD_SIZE': str(p)}) == ('auto', p, 'opendde_kernel')


@pytest.mark.parametrize('env', [dict(OPENDDE_KERNEL='bad'), dict(WORLD_SIZE='4', OPENDDE_KERNEL_CP_SIZE='2'),
    dict(WORLD_SIZE='2', OPENDDE_KERNEL_CP_SIZE='2', LIFERNEL_CP_SIZE='1'),
    dict(WORLD_SIZE='0'), dict(LIFERNEL_INFERENCE_BACKEND='bad')])
def test_invalid_or_ambiguous_configuration_is_not_silently_ignored(env):
    with pytest.raises(ValueError):
        native.settings(env)


@pytest.mark.parametrize('blocked_key', ['LIFERNEL_CP_LOCAL_ACCELERATION',
    'LIFERNEL_CP_OWNED_TRUNK_ROWS', 'LIFERNEL_CP_OWNED_DIFFUSION_PAIR',
    'LIFERNEL_CP_DIFFUSION_QUERY_SHARD'])
def test_source_trunk_prerequisites_are_checked_before_loading_a_model(blocked_key):
    env = dict(WORLD_SIZE='4', LIFERNEL_CP_SOURCE_TRUNK_PAIR='1',
               LIFERNEL_CP_OWNED_TRUNK_ROWS='1', LIFERNEL_CP_OWNED_DIFFUSION_PAIR='1',
               LIFERNEL_CP_DIFFUSION_QUERY_SHARD='1')
    assert native.settings(env) == ('auto', 4, 'opendde_kernel')
    env[blocked_key] = '0'
    with pytest.raises(ValueError, match=blocked_key + '=1'):
        native.settings(env)


def test_source_trunk_flag_does_not_change_explicit_torch_control_or_p1():
    opt_in = dict(LIFERNEL_CP_SOURCE_TRUNK_PAIR='1', LIFERNEL_CP_LOCAL_ACCELERATION='0')
    assert native.settings(opt_in) == ('auto', 1, 'opendde_kernel')
    control = dict(opt_in, WORLD_SIZE='4', LIFERNEL_INFERENCE_BACKEND='torch')
    assert native.settings(control) == ('auto', 4, 'torch')


@pytest.mark.parametrize('supported,expected', [(False, 'consumer differs'), (True, 'requires CUDA')])
def test_explicit_source_trunk_never_auto_falls_back(monkeypatch, supported, expected):
    import sys
    from types import ModuleType

    inference = ModuleType('runner.inference')
    inference.InferenceRunner = type('TestRunner', (), {})
    monkeypatch.setitem(sys.modules, 'runner.inference', inference)
    monkeypatch.setattr(native, '_supported', lambda cls: supported)
    monkeypatch.setenv('OPENDDE_KERNEL', 'auto')
    monkeypatch.setenv('WORLD_SIZE', '4')
    monkeypatch.setenv('LIFERNEL_CP_SOURCE_TRUNK_PAIR', '1')
    monkeypatch.setenv('LIFERNEL_CP_OWNED_TRUNK_ROWS', '1')
    monkeypatch.setenv('LIFERNEL_CP_OWNED_DIFFUSION_PAIR', '1')
    monkeypatch.setenv('LIFERNEL_CP_DIFFUSION_QUERY_SHARD', '1')
    with pytest.raises(RuntimeError, match=expected):
        with native.opendde_inference_context(SimpleNamespace(device='cpu')):
            pytest.fail('explicit source trunk must not fall back')


def test_disabled_does_not_require_consumer_or_torch(monkeypatch):
    monkeypatch.setenv('OPENDDE_KERNEL', '0')
    with native.opendde_inference_context(SimpleNamespace()):
        pass


def test_partial_input_config_defers_to_opendde_only_in_auto_mode(monkeypatch):
    import sys
    from types import ModuleType

    inference = ModuleType('runner.inference')
    inference.InferenceRunner = type('Runner', (), {})
    monkeypatch.setitem(sys.modules, 'runner.inference', inference)
    monkeypatch.setattr(native, '_supported', lambda cls: True)
    configs = SimpleNamespace(dump_dir='out')
    monkeypatch.setenv('OPENDDE_KERNEL', 'auto')
    with native.opendde_inference_context(configs):
        assert not native._ACTIVE.get()
    monkeypatch.setenv('OPENDDE_KERNEL', '1')
    with pytest.raises(RuntimeError, match='device setting'):
        with native.opendde_inference_context(configs):
            pytest.fail('explicit activation requires a full configuration')


def test_environment_restores_changes_and_exceptions(monkeypatch):
    monkeypatch.setenv('NATIVE_TEST_ORIGINAL', 'same')
    before = dict(os.environ)
    with pytest.raises(RuntimeError):
        with native._environment({'NATIVE_TEST_NEW': 'yes'}):
            os.environ['NATIVE_TEST_ORIGINAL'] = 'changed'
            os.environ['NATIVE_TEST_ADAPTER_SIDE_EFFECT'] = 'value'
            raise RuntimeError('controlled')
    assert dict(os.environ) == before


def test_unqualified_release_is_not_a_default():
    assert native.CP_DEFAULTS['LIFERNEL_CP_RELEASE_DEAD_TRUNK_FEATURES'] == '0'


def test_unknown_predict_source_is_declined():
    class Runner:
        def predict(self, data):
            return data
    assert not native._supported(Runner)


def test_runner_interface_is_independent_of_source_file():
    from functools import wraps
    scope = dict(__name__='runner.inference', wraps=wraps,
                 update_inference_configs=lambda *args: None)
    source = """
def wrapper(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapped
class InferenceRunner:
    def __init__(self, configs): pass
    def load_checkpoint(self): pass
    def predict_job(self, job, seed): pass
    @wrapper
    def predict(self, data):
        update_inference_configs(None, None)
"""
    for text in (source, '# unrelated release change\n' + source):
        exec(compile(text, '<consumer>', 'exec'), scope)
        assert native._supported(scope['InferenceRunner'])
    scope['InferenceRunner'].OPENDDE_KERNEL_RUNNER_API = 2
    assert not native._supported(scope['InferenceRunner'])
    exec(source.replace('predict(self, data)', 'predict(self, data, required)'), scope)
    assert not native._supported(scope['InferenceRunner'])


@pytest.mark.parametrize('mode', ['auto', '1'])
def test_incompatible_consumer_entry_warns_or_rejects_before_model_creation(monkeypatch, mode):
    import sys
    from types import ModuleType
    class DifferentRunner:
        def predict(self, data):
            return data
    runner = ModuleType('runner')
    runner.__path__ = []
    inference = ModuleType('runner.inference')
    inference.InferenceRunner = DifferentRunner
    monkeypatch.setitem(sys.modules, 'runner', runner)
    monkeypatch.setitem(sys.modules, 'runner.inference', inference)
    monkeypatch.setenv('OPENDDE_KERNEL', mode)
    monkeypatch.setenv('WORLD_SIZE', '1')
    monkeypatch.delenv('LIFERNEL_CP_SIZE', raising=False)
    monkeypatch.delenv('OPENDDE_KERNEL_CP_SIZE', raising=False)
    if mode == 'auto':
        with pytest.warns(RuntimeWarning, match='consumer differs'):
            with native.opendde_inference_context(SimpleNamespace()):
                pass
    else:
        with pytest.raises(RuntimeError, match='consumer differs'):
            with native.opendde_inference_context(SimpleNamespace()):
                pytest.fail('strict mismatch must not enter inference')


def test_single_card_defaults_preserve_existing_converged_runner():
    import ast
    from pathlib import Path
    keys = {'LIFERNEL_COMPONENT_PROFILE', 'LIFERNEL_FALLBACK_BACKEND',
            'LIFERNEL_FLASHPAIRFORMER', 'LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION',
            'LIFERNEL_TUNE', 'LIFERNEL_FP8'}
    folder = Path(native.__file__).parent
    values = []
    for filename in ('opendde_native.py', 'converged_runner.py'):
        tree = ast.parse((folder/filename).read_text())
        matches = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == 'dict'
                   and {item.arg for item in node.keywords} == keys]
        assert len(matches) == 1
        values.append({item.arg:ast.literal_eval(item.value) for item in matches[0].keywords})
    assert values[0] == values[1]


@pytest.mark.parametrize('attribute', ['_lifernel_original_init', '_lifernel_original_init_model'])
def test_source_trunk_rejects_a_preinstalled_launcher(monkeypatch, attribute):
    import sys
    from types import ModuleType

    inference = ModuleType('runner.inference')
    inference.InferenceRunner = type('LegacyRunner', (), {attribute: object()})
    monkeypatch.setitem(sys.modules, 'runner.inference', inference)
    for key, value in dict(WORLD_SIZE='4', LIFERNEL_CP_SOURCE_TRUNK_PAIR='1',
                          LIFERNEL_CP_OWNED_TRUNK_ROWS='1',
                          LIFERNEL_CP_OWNED_DIFFUSION_PAIR='1',
                          LIFERNEL_CP_DIFFUSION_QUERY_SHARD='1').items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match='existing kernel launcher'):
        with native.opendde_inference_context(SimpleNamespace()):
            pytest.fail('the old launcher must not silently handle the requested option')
    monkeypatch.setenv('LIFERNEL_CP_SOURCE_TRUNK_PAIR', '0')
    with native.opendde_inference_context(SimpleNamespace()):
        pass
def test_reference_bf16_rebinds_only_reviewed_method_globals():
    from functools import wraps
    from types import FunctionType, SimpleNamespace
    from opendde_kernel.integrations.opendde_native import _p1_predict_with_reference_amp

    def predict(self, data):
        return update_inference_configs(self.configs, data)  # noqa: F821 - supplied by the runner

    def stock(cfg, n):
        cfg.skip_amp.sample_diffusion = cfg.skip_amp.confidence_head = True
        return cfg

    def no_grad():
        def decorate(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper
        return decorate

    original = no_grad()(FunctionType(predict.__code__, {'update_inference_configs': stock}))
    bound = _p1_predict_with_reference_amp(original, no_grad)
    self = SimpleNamespace(configs=SimpleNamespace(skip_amp=SimpleNamespace()))
    assert original(self, 201).skip_amp.sample_diffusion
    result = bound(self, 201)
    assert not result.skip_amp.sample_diffusion and not result.skip_amp.confidence_head
    assert original(self, 201).skip_amp.confidence_head
    with pytest.raises(RuntimeError, match='Unrecognized'):
        _p1_predict_with_reference_amp(lambda: None, no_grad)


def test_public_memory_and_numeric_modes_expand_cleanly():
    assert native.settings({'WORLD_SIZE': '4', 'OPENDDE_KERNEL_MEMORY_MODE': 'low_memory'}) == (
        'auto', 4, 'opendde_kernel',
    )
    assert native.settings({'WORLD_SIZE': '4', 'OPENDDE_KERNEL_NUMERIC_MODE': 'compat'}) == (
        'auto', 4, 'opendde_kernel',
    )
    assert native.settings({'WORLD_SIZE': '2', 'OPENDDE_KERNEL_BACKEND': 'torch'}) == (
        'auto', 2, 'torch',
    )
    overrides = native._public_cp_overrides({'OPENDDE_KERNEL_MEMORY_MODE': 'low_memory'})
    assert overrides == native.ROW_OWNED_CP_DEFAULTS
    compat = native._public_cp_overrides({'OPENDDE_KERNEL_NUMERIC_MODE': 'compat'})
    assert compat['LIFERNEL_CP_SOURCE_TRUNK_PAIR'] == '1'
    assert compat['LIFERNEL_CP_OWNED_TRUNK_ROWS'] == '1'
    for bad in (
        {'OPENDDE_KERNEL_MEMORY_MODE': 'invalid'},
        {'OPENDDE_KERNEL_NUMERIC_MODE': 'invalid'},
        {'OPENDDE_KERNEL_BACKEND': 'torch', 'LIFERNEL_INFERENCE_BACKEND': 'cueq'},
    ):
        with pytest.raises(ValueError):
            native.settings(bad)


def test_default_cp_profile_falls_back_when_bioir_is_absent(monkeypatch):
    monkeypatch.setattr(native, '_bioir_available', lambda: False)
    assert native._default_cp_profile({}) == 'portable-v2'
    assert native._default_cp_profile({'LIFERNEL_CP_INFERENCE_PROFILE': 'portable-v3'}) == 'portable-v3'
    monkeypatch.setattr(native, '_bioir_available', lambda: True)
    assert native._default_cp_profile({}) == 'portable-v3'
