"""Diagnostic-only compact storage for exact 0/1 relative-position features."""
import hashlib
import inspect

EXPECTED = 'b90bc9b93fa14ea0fa87cc37836169f2e8c3cf2ed80d6cb634ae6de3a0d46f0b'


def rewrite(source):
    marker = '    with torch.no_grad():\n'
    dtype = 'device=asym.device, dtype=torch.float32)'
    if source.count(marker) != 1 or source.count(dtype) != 1:
        raise ValueError('Relative-position source drift')
    source = source.replace(marker, '''    compact_storage = (
        asym.is_cuda and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
''' + marker)
    return source.replace(dtype, 'device=asym.device, dtype=torch.bfloat16 if compact_storage else torch.float32)')


def install(module, event):
    original = module.generate_relative_position_rows
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED:
        raise ValueError('Not the frozen D relative-position generator')
    changed = rewrite(source)
    namespace = dict(original.__globals__)
    exec(compile(changed, '<v040-compact-relp-candidate>', 'exec'), namespace)
    candidate = namespace[original.__name__]

    def generate(*args, **kwargs):
        result = candidate(*args, **kwargs)
        event(result['relp'])
        return result

    module.generate_relative_position_rows = generate

    def restore():
        assert module.generate_relative_position_rows is generate
        module.generate_relative_position_rows = original

    return restore, dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         candidate_sha256=hashlib.sha256(changed.encode()).hexdigest())
