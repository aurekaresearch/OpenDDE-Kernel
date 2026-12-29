"""Release dead trunk features only in a verified fresh CPU-to-CUDA prediction.

The frozen runner copies the CPU feature dictionary to CUDA. Removing keys
from that private copy cannot mutate the caller's reusable CPU input. Direct
GPU callers and unknown runners retain the original conservative behaviour.
No tensor values, dtypes, arithmetic or live diffusion features are changed.
"""
from contextvars import ContextVar
from functools import wraps
import hashlib
import inspect
from pathlib import Path

_OWNED = ContextVar('lifernel_owned_prediction_features', default=False)
_RUNNER_SHA = '4d3d3b00cba6eb14670d51763fdc73386f2155446e9ea961be96658a095b1ed2'
_DEVICE_SHA = 'caa4848d417802903465eb958fcf49c3a66d62592a6c0cca19fc968f8dd3a966'
# Match reviewed pairs only. Both versions construct a fresh feature tree.
_DEVICE_FOR_RUNNER = {
    _RUNNER_SHA: _DEVICE_SHA,
    # Public OpenDDE 2.0.0 runner/inference.py and opendde/utils/torch_utils.py
    '5f61b47ac2da035607bcdc0aba415aab3d45e15a154b26edf9f7f6f17f017492':
        'e8598d860ad64d47dc2af5b133ff15ee8703b4c9f79f0951a4836646ad9e96f3',
}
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
    path = Path(function.__code__.co_filename)
    expected = None if path.is_symlink() else _DEVICE_FOR_RUNNER.get(
        hashlib.sha256(path.read_bytes()).hexdigest())
    if expected is None:
        raise ValueError('Not the frozen fresh-input runner')
    copier = function.__globals__.get('to_device')
    if not inspect.isfunction(copier) or copier.__code__.co_name != 'to_device':
        raise ValueError('Unrecognized fresh-input device copier')
    path = Path(copier.__code__.co_filename)
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Not the frozen nonmutating device copier')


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
    # Exact dead-key set already deleted by the frozen consumer on its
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
