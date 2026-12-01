# Operator API

Standalone operators run directly in PyTorch without OpenDDE, checkpoints, or chemical databases.

```bash
python examples/triangle_attention.py --device cpu --backend torch
python examples/triangle_attention.py --device cuda --backend cuda --tokens 128
```

```python
from opendde_kernel import triangle_attention_update

# x: [..., N, N, C], mask: [..., N, N] or None
# weights: TriangleAttentionWeights, policy: ExecutionPolicy
y = triangle_attention_update(
    x, mask, weights, starting=True,
    save_backward_state=False, policy=policy,
)
```

Use `triangle_attention_update_capability(policy=policy)` to check operator availability on the active device. `triangle_multiplicative_update` accepts `TriangleMultiplicationWeights` and `direction="outgoing"` or `"incoming"`.

See the runnable scripts in [examples/triangle_attention.py](../examples/triangle_attention.py) and [examples/opendde_backend_selection.py](../examples/opendde_backend_selection.py).

## Model integration

For drop-in OpenDDE CLI usage, see [OpenDDE CLI inference](../README.md#opendde-cli-inference) and [Installation & Compatibility](INSTALLATION.md#runtime-environment-variables). Importing `opendde_kernel` does not patch models automatically. If using the programmatic hook API (`opendde_kernel.enable(...)`), call `disable()` when finished and avoid attaching multiple hooks concurrently to the same model instance.

## Diagnostics and device dispatch

Check installed binaries, PyTorch/CUDA ABI, and active kernel dispatch:

```bash
opendde-kernel-doctor
python -m opendde_kernel.arch --json
```

When benchmarking custom operators, warm up once to separate first-use JIT/Triton compilation from steady-state latency.
