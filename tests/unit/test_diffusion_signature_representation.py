import torch
from opendde_kernel.integrations import opendde_diffusion_fusion as fusion


def test_native_representation_has_stable_hash_and_all_fields():
    p = torch.nn.Parameter(torch.empty(4, 4))
    key = fusion._tensor_cache_signature(p)
    assert len(key) == 8 and key == fusion._tensor_cache_signature(p)
    assert hash(key) == hash(fusion._tensor_cache_signature(p))
    assert type(key[2]) is int and type(key[3]) is torch.device and type(key[5]) is torch.Size
    assert hash(key[5]) == hash(tuple(p.shape))
    assert key[0] == id(p) and key[1] == p.data_ptr() and key[4] == p.dtype
    assert key[6] == p.stride() and key[7] == p.storage_offset()


def test_version_rebinding_identity_stride_offset_and_dtype_invalidate():
    p = torch.nn.Parameter(torch.zeros(4, 4))
    previous = fusion._tensor_cache_signature(p)
    with torch.no_grad():
        p.add_(1)
    assert fusion._tensor_cache_signature(p) != previous
    previous = fusion._tensor_cache_signature(p)
    old_version = p._version
    p.data = p.detach().clone()
    assert p._version == old_version and fusion._tensor_cache_signature(p) != previous
    previous = fusion._tensor_cache_signature(p)
    old_ptr = p.data_ptr()
    p.data = p.data.t()
    assert p.data_ptr() == old_ptr and fusion._tensor_cache_signature(p) != previous
    base = torch.empty(17)
    p.data = base[1:].view(4, 4)
    previous = fusion._tensor_cache_signature(p)
    assert previous[7] == 1
    p.data = base[:16].view(4, 4)
    assert fusion._tensor_cache_signature(p) != previous
    previous = fusion._tensor_cache_signature(p)
    p.data = p.data.to(torch.bfloat16)
    assert fusion._tensor_cache_signature(p) != previous
    replacement = torch.nn.Parameter(p.detach())
    assert replacement.data_ptr() == p.data_ptr()
    assert fusion._tensor_cache_signature(replacement) != fusion._tensor_cache_signature(p)


def test_device_key_is_immutable_and_distinguishes_devices_without_cuda():
    p = torch.empty(4, 4)
    key = fusion._tensor_cache_signature(p)
    meta = fusion._tensor_cache_signature(torch.empty(4, 4, device="meta"))
    assert key[3] == torch.device("cpu") and meta[3] == torch.device("meta")
    assert key[3] != meta[3]
    cuda0 = key[:3] + (torch.device("cuda:0"),) + key[4:]
    cuda1 = key[:3] + (torch.device("cuda:1"),) + key[4:]
    assert cuda0 != cuda1 and hash(cuda0) == hash(tuple(cuda0))


def test_custom_tensor_and_fake_keep_legacy_representation():
    class Custom(torch.Tensor):
        pass
    value = torch.empty(4, 4).as_subclass(Custom)
    key = fusion._tensor_cache_signature(value)
    assert type(key[3]) is str and type(key[5]) is tuple
    class Fake:
        _version = 0
        device = "custom:0"
        dtype = "fp32"
        shape = [4, 4]
        def data_ptr(self): return 17
        def stride(self): return [4, 1]
        def storage_offset(self): return 1
    fake = Fake()
    assert fusion._tensor_cache_signature(fake) == (id(fake), 17, 0, "custom:0", "fp32", (4, 4), (4, 1), 1)
