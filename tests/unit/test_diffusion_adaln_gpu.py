"""Real Triton AdaLN rounding tests; not a full-model acceptance gate."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from opendde_kernel.ops import diffusion_block_elementwise as ew

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("channels", [32, 128, 768])
@pytest.mark.parametrize("projection_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_triton_adaln_preserves_projection_sigmoid_rounding(
    channels, projection_dtype, output_dtype, monkeypatch
):
    monkeypatch.setenv("LIFERNEL_DIFFUSION_ELEMENTWISE_MEMBER", "triton")
    generator = torch.Generator(device="cuda").manual_seed(101)
    a = torch.randn((7, channels), generator=generator, device="cuda", dtype=torch.float32)
    # Strided rows reproduce a slice of the packed projection storage.
    storage = torch.randn((7, 2 * channels + 16), generator=generator, device="cuda")
    y = storage.to(projection_dtype)[:, :2 * channels]
    assert ew._use_triton(a, y), "test must execute Triton, not the eager fallback"
    normalized = torch.nn.functional.layer_norm(a, (channels,), eps=1e-5)
    expected = (torch.sigmoid(y[:, :channels]) * normalized + y[:, channels:]).to(output_dtype)
    actual = ew.adaln(a, y, 1e-5, output_dtype)
    assert actual.dtype == output_dtype
    assert torch.isfinite(actual).all()
    # Different LN reduction/FMA order may contribute fp32 roundoff. Missing
    # BF16 sigmoid rounding is much larger and fails this same-input contract.
    atol, rtol = (0.0078125, 0.0078125) if output_dtype == torch.bfloat16 else (2e-5, 2e-5)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_triton_fp32_output_distinguishes_unrounded_bf16_sigmoid(monkeypatch):
    monkeypatch.setenv("LIFERNEL_DIFFUSION_ELEMENTWISE_MEMBER", "triton")
    a = torch.linspace(-2, 2, 32, device="cuda").expand(4, -1).contiguous()
    y = torch.zeros((4, 64), dtype=torch.bfloat16, device="cuda")
    # At scale2 the BF16 sigmoid rounding gap comfortably exceeds1e-3
    # after this normalization; scale1 can fall just below that sentinel.
    y[:, :32] = 2
    assert ew._use_triton(a, y)
    normalized = torch.nn.functional.layer_norm(a, (32,), eps=1e-5)
    rounded = torch.sigmoid(y[:, :32]).float() * normalized
    unrounded = torch.sigmoid(y[:, :32].float()) * normalized
    assert (unrounded - rounded).abs().max().item() > 1e-3
    actual = ew.adaln(a, y, 1e-5, torch.float32)
    torch.testing.assert_close(actual, rounded, atol=2e-5, rtol=2e-5)
