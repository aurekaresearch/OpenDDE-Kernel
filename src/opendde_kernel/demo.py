"""Model-free installation check. This uses Torch, not a GPU speed benchmark."""
from __future__ import annotations

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--tokens", default=8, type=int)
    args = parser.parse_args(argv)
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    try:
        import torch
    except ImportError:
        parser.error('Install the demo dependency: python -m pip install ".[demo]"')
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or install a compatible CUDA PyTorch environment")
    from opendde_kernel import (
        Backend, ExecutionPolicy, TriangleAttentionWeights, triangle_attention_update,
    )
    torch.manual_seed(101)
    device = torch.device(args.device)
    def rand(*shape):
        return torch.randn(*shape, device=device) * 0.1
    x = rand(args.tokens, args.tokens, 8).requires_grad_()
    weights = TriangleAttentionWeights(
        torch.ones(8, device=device), torch.zeros(8, device=device), rand(2, 8),
        rand(8, 8), rand(8, 8), rand(8, 8), rand(8, 8), rand(8, 8))
    output = triangle_attention_update(x, None, weights, starting=True,
        save_backward_state=True, policy=ExecutionPolicy(backend=Backend.TORCH))
    output.square().mean().backward()
    assert output.shape == x.shape and torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    print(json.dumps({"check": "PASS", "backend": "torch-reference", "device": args.device,
                      "shape": list(output.shape), "forward_finite": True,
                      "input_gradient_finite": True, "full_model_or_speed_qualification": False}))


if __name__ == "__main__":
    main()
