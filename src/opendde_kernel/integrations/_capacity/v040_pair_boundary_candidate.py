"""Move an already-required large contiguous copy to the block boundary."""
import hashlib
import inspect
import textwrap

EXPECTED = '7dc3d4c9abd4d4689aaa031dae9e77466d861d12534d39b608bcc6dd0adac3da'


def canonicalize(result, enabled):
    s, z = result
    return (s, z.contiguous()) if enabled and not z.is_contiguous() else result


def install(adapter_class, torch, event, threshold_bytes=4 * 1024**3):
    original = adapter_class._block_forward
    source = textwrap.dedent(inspect.getsource(original))
    # Accept only the reviewed fresh-transition-output substitution in
    # addition to the original block; all other source changes still fail.
    reviewed = '''    from ._capacity.v040_update_residual_reuse import reuse_transition
    reused_transition = reuse_transition(z_local,transition,block.training)
    z_local = z_local + transition if reused_transition is None else reused_transition
'''
    if source.count(reviewed) == 1:
        source = source.replace(reviewed, '    z_local = z_local + transition\n')
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED:
        raise ValueError('Not the frozen D Pairformer block adapter')

    def forward(self, block, *args, **kwargs):
        result = original(self, block, *args, **kwargs)
        value = result[1]
        enabled = (not block.training and not torch.is_grad_enabled()
                   and value.is_cuda and not value.requires_grad
                   and value.numel() * value.element_size() >= threshold_bytes)
        output = canonicalize(result, enabled)
        if enabled:
            event(value, output[1])
        return output

    adapter_class._block_forward = forward

    def restore():
        assert adapter_class._block_forward is forward
        adapter_class._block_forward = original
    return restore
