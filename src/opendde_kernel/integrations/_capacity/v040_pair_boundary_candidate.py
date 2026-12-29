"""Move an already-required large contiguous copy to the block boundary."""
import inspect


def canonicalize(result, enabled):
    s, z = result
    return (s, z.contiguous()) if enabled and not z.is_contiguous() else result


def install(adapter_class, torch, event, threshold_bytes=4 * 1024**3):
    original = adapter_class._block_forward
    if tuple(inspect.signature(original).parameters)[:2] != ("self", "block"):
        raise ValueError("Unsupported Pairformer block adapter signature")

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
