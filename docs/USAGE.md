# Operator API

Standalone operators do not require OpenDDE, model weights or datasets.

```bash
python examples/triangle_attention.py --device cpu --backend torch
python examples/triangle_attention.py --device cuda --backend cuda --tokens 128
```

The CUDA command requires a compatible native build. The example constructs
`TriangleAttentionWeights`, an `ExecutionPolicy`, input tensors and masks, then
checks output shape and finite values.

```python
from opendde_kernel import triangle_attention_update

y = triangle_attention_update(
    x, mask, weights, starting=True,
    save_backward_state=False, policy=policy,
)
```

`x` has shape `[..., N, N, C]`; mask is `[..., N, N]` or `None`. Use
`triangle_attention_update_capability(policy=policy)` to query availability.
`triangle_multiplicative_update` accepts `TriangleMultiplicationWeights` and
`direction="outgoing"` or `"incoming"`. See the complete
[triangle-attention example](../examples/triangle_attention.py) and
[backend-selection example](../examples/opendde_backend_selection.py).

## Model integration

The original OpenDDE command integration is described in the [README](../README.md#opendde-inference).
It requires the [compatible consumer](COMPATIBILITY.md#opendde-integration).
Importing the package alone does not install model hooks. Applications using
the programmatic model-hook API should call `disable()` after use and must not
install multiple owners on the same model concurrently.

## Device selection

```bash
python -m opendde_kernel.arch --json
```

The report identifies selected members and rejection/fallback reasons.
First use can compile or tune members; keep first-use and resident timings
separate. A Torch fallback is a correctness route, not proof of CUDA execution.
The legacy doctor/backend-install commands target older binary contracts;
the environment matrix and actual selected member define current support.
