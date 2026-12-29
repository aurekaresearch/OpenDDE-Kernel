"""Release dead trunk features only in a verified fresh CPU-to-CUDA prediction.

The inference runner copies the CPU feature dictionary to CUDA. Removing keys
from that private copy cannot mutate the caller's reusable CPU input. Direct
GPU callers and unknown runners retain the original conservative behaviour.
No tensor values, dtypes, arithmetic or live diffusion features are changed.
"""
from contextvars import ContextVar
from functools import wraps
import inspect

_OWNED = ContextVar('lifernel_owned_prediction_features', default=False)
_DEAD = frozenset(('msa', 'has_deletion', 'deletion_value', 'profile', 'deletion_mean'))


def _cpu_features(value, torch):
    if isinstance(value, torch.Tensor):
        return value.device.type == 'cpu'
    if isinstance(value, dict):
        return all(_cpu_features(item, torch) for item in value.values())
    # to_device does not recursively copy sequence containers. Do not infer
    # ownership for custom/container objects whose alias contract is unknown.
    return value is None or isinstance(value, (str, int, float, bool))


def _validate_runner(runner_class, original):
    function = inspect.unwrap(original)
    if (function.__module__ != 'runner.inference'
            or function.__qualname__ != 'InferenceRunner.predict'
            or function.__code__.co_name != 'predict'):
        raise ValueError('Unrecognized fresh-input prediction callable')
    copier = function.__globals__.get('to_device')
    if (not inspect.isfunction(copier) or copier.__name__ != 'to_device'
            or 'to_device' not in function.__code__.co_names):
        raise ValueError('Unrecognized fresh-input device copier')
    # Probe container ownership directly without transferring a tensor.
    probe = {'nested': {}}
    copied = copier(probe, 'cpu')
    if (not isinstance(copied, dict) or copied != probe or copied is probe
            or copied.get('nested') is probe.get('nested')):
        raise ValueError('The device copier must return fresh feature dictionaries')


def install(runner_class, torch):
    original = runner_class.predict
    _validate_runner(runner_class, original)

    @wraps(original)
    def predict(self, data, *args, **kwargs):
        features = data.get('input_feature_dict') if isinstance(data, dict) else None
        owned = (getattr(getattr(self, 'device', None), 'type', None) == 'cuda'
                 and not getattr(getattr(self, 'model', None), 'training', True)
                 and isinstance(features, dict) and _cpu_features(features, torch))
        token = _OWNED.set(owned)
        try:
            return original(self, data, *args, **kwargs)
        finally:
            _OWNED.reset(token)

    runner_class.predict = predict

    def restore():
        assert runner_class.predict is predict
        runner_class.predict = original
    return restore


def release(model, mode, structural, residue, torch, event):
    if (not _OWNED.get() or mode != 'inference' or model.training
            or torch.is_grad_enabled()):
        return
    # Dead-key set already deleted by the consumer on its
    # structural branch. The residue branch is still aliased by outer frames.
    before = torch.cuda.memory_allocated()
    removed = []
    for features in (structural, residue):
        for key in tuple(features):
            if isinstance(key, str) and ('template_' in key or key in _DEAD):
                del features[key]
                removed.append(key)
    event(dict(keys=removed, allocated_before=before,
               allocated_after=torch.cuda.memory_allocated()))
