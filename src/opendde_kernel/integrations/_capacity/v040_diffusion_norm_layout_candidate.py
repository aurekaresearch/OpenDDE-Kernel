"""Explicit inference diagnostic: normalize rows directly into target layout."""
import hashlib
import inspect
import textwrap

EXPECTED = '685afdc4ce586c740138878e0e3c2c47a17d4a186c0c2b02efb5b9bc4bd846a5'
# OpenDDE 2.0.0 retains the same ownership and rewrite sites.
PUBLIC_V2_EXPECTED = '9d3c8eeb486f562643ea87e9dbdb2d89c4d2ff920273bc1f5b472dd44cf42b5d'


def normalize_rows(normalize, value, torch, rows=32):
    if value.ndim != 3 or rows < 1:
        raise ValueError('Expected unbatched pair and positive chunk size')
    n, m, channels = value.shape
    output = torch.empty((channels, n, m), dtype=torch.float32, device=value.device)
    for start in range(0, n, rows):
        end = min(start + rows, n)
        normalized = normalize(value[start:end].to(dtype=torch.float32))
        output[:, start:end, :].copy_(normalized.permute(2, 0, 1))
        del normalized
    return output


def install(module_class, torch, event, threshold_bytes=8 * 1024**3):
    original = module_class.f_forward
    source = textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest() not in (EXPECTED, PUBLIC_V2_EXPECTED):
        raise ValueError('Not the frozen diffusion f_forward')
    old = '''        z = self.normalize(z_pair.to(dtype=torch.float32))
        z = permute_final_dims(z, [2, 0, 1]).contiguous()'''
    assert source.count(old) == 1
    source = source.replace(old, '        z = _v040_normalize_layout(self, z_pair)')

    def normalize_layout(self, value):
        enabled = (not self.training and not torch.is_grad_enabled() and not value.requires_grad
                   and value.is_cuda and value.ndim == 3 and value.numel() * 4 >= threshold_bytes)
        if not enabled:
            z = self.normalize(value.to(dtype=torch.float32))
            return original.__globals__['permute_final_dims'](z, [2, 0, 1]).contiguous()
        output = normalize_rows(self.normalize, value, torch)
        event(value, output)
        return output

    namespace = dict(original.__globals__, _v040_normalize_layout=normalize_layout)
    exec(compile(source, '<v040-diffusion-norm-layout>', 'exec'), namespace)
    candidate = namespace['f_forward']
    module_class.f_forward = candidate

    def restore():
        assert module_class.f_forward is candidate
        module_class.f_forward = original
    return restore
