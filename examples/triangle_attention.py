"""Model-free functional API example; Torch mode needs no CUDA extension."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('torch', 'cuda'), default='torch')
    parser.add_argument('--tokens', type=int, default=32)
    args = parser.parse_args()
    import torch
    from opendde_kernel import (
        Backend, ExecutionPolicy, NumericalMode, TriangleAttentionWeights,
        triangle_attention_update, triangle_attention_update_capability,
    )
    torch.manual_seed(101)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    channels, heads, head_dim = 64, 4, 16
    def weight(rows, columns):
        return torch.randn(rows, columns, device=device, dtype=dtype) / columns**.5
    x = torch.randn(args.tokens, args.tokens, channels, device=device, dtype=dtype)
    weights = TriangleAttentionWeights(
        norm_weight=torch.ones(channels, device=device, dtype=dtype),
        norm_bias=torch.zeros(channels, device=device, dtype=dtype),
        triangle_bias_weight=weight(heads, channels),
        q_weight=weight(heads*head_dim, channels), k_weight=weight(heads*head_dim, channels),
        v_weight=weight(heads*head_dim, channels), output_weight=weight(channels, heads*head_dim),
        gate_weight=weight(heads*head_dim, channels))
    policy = ExecutionPolicy(backend=Backend(args.backend), numerical_mode=NumericalMode.COMPATIBILITY)
    print(triangle_attention_update_capability(policy=policy))
    y = triangle_attention_update(x, None, weights, starting=True,
                                  save_backward_state=False, policy=policy)
    assert y.shape == x.shape and bool(torch.isfinite(y).all())
    print({'shape': list(y.shape), 'dtype': str(y.dtype), 'device': str(y.device), 'finite': True})


if __name__ == '__main__':
    main()
