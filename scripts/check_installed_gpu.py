"""Check a wheel installation on one visible NVIDIA device, without compiling extensions."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path
import sys
import zipfile


def main():
    if not __debug__:
        sys.exit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    wheel = parser.parse_args().wheel
    host = platform.machine()
    assert host in ("aarch64", "x86_64") and sys.platform == "linux"
    manifest = json.loads((Path(__file__).resolve().parents[1]/"wheels/manifest.json").read_bytes())[host]
    assert wheel.name == manifest["filename"]
    with wheel.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["sha256"]
    dist = importlib.metadata.distribution("opendde-kernel")
    with zipfile.ZipFile(wheel) as archive:
        files = [p for p in archive.namelist() if p.startswith("opendde_kernel/")]
        for member in files:
            assert Path(dist.locate_file(member)).read_bytes() == archive.read(member), member
    import torch
    import opendde_kernel
    from opendde_kernel.ops.cuda_library import load_cuda_library
    package = Path(opendde_kernel.__file__).resolve().parent
    assert package == Path(dist.locate_file("opendde_kernel")).resolve()
    assert (importlib.util.find_spec("opendde_kernel.ops.refiner_capacity") is not None) == (host == "aarch64")
    abi = json.loads((package / "native_abi.json").read_bytes())
    assert abi.get("cpu_arch", "x86_64") == host and torch.cuda.device_count() == 1
    assert torch.__version__ == abi["torch"] and torch.version.cuda == abi["cuda_runtime"]
    abi.setdefault("library", "lifernel_cuda.so")
    so = load_cuda_library(package / "lib" / abi["library"]).resolve()
    assert so == package / "lib" / abi["library"] and str(so) in Path("/proc/self/maps").read_text()
    assert hashlib.sha256(so.read_bytes()).hexdigest() == abi["core_sha256"]
    device = torch.cuda.get_device_properties(0)
    errors = {}
    for dtype, tol in [(torch.float32, 2e-6), (torch.bfloat16, 0.008)]:
        x = torch.linspace(-1, 1, 336, device="cuda").reshape(2, 3, 8, 7).to(dtype)
        g = x.flip(-1).contiguous()
        y = torch.ops.lifernel.sigmoid_multiply(x, g)
        torch.cuda.synchronize()
        ref = (x.float() * g.float().sigmoid()).to(dtype)
        torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
        errors[str(dtype)] = (y.float() - ref.float()).abs().max().item()
    print(json.dumps(dict(host=host, wheel=manifest, package=str(package), core=abi["core_sha256"],
                          torch=torch.__version__, cuda=torch.version.cuda, files=len(files),
                          device=device.name, cc=[device.major, device.minor],
                          sigmoid_multiply_max_abs=errors)))


if __name__ == "__main__":
    main()
