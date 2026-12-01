#!/usr/bin/env python3
"""Check the installed product, original CLI hook and selected native core."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu-check", action="store_true")
    args = parser.parse_args(argv)
    import torch
    from runner.inference import InferenceRunner

    import opendde_kernel
    from opendde_kernel.integrations.opendde_native import _supported

    if sys.version_info[:2] != (3, 14) or torch.__version__ != "2.15.0+cu132":
        raise RuntimeError("Expected Python 3.14 and Torch 2.15.0+cu132. Activate the installed environment.")
    for name, wanted in [("triton", "3.9.0"), ("cuequivariance", "0.13.0"),
                         ("bionemo-ir", "0.2.1+opendde1")]:
        if metadata.version(name) != wanted:
            raise RuntimeError(name + " does not match the bundled runtime profile")
    if not _supported(InferenceRunner):
        raise RuntimeError("The installed OpenDDE runner does not implement the inference interface required by this Kernel.")
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text())
    core = Path(opendde_kernel.__file__).parent / "lib/lifernel_cuda.so"
    if not core.is_file() or hashlib.sha256(core.read_bytes()).hexdigest() != manifest["native_core_sha256"]:
        raise RuntimeError("The installed native core is missing or differs from this bundle")
    subprocess.run([sys.executable, "-m", "opendde_kernel.demo"], check=True)
    subprocess.run([str(Path(sys.executable).parent / "opendde"), "pred", "--help"], check=True,
                   stdout=subprocess.DEVNULL)
    result = dict(python=sys.version.split()[0], torch=torch.__version__,
                  kernel=metadata.version("opendde-kernel"), consumer_contract="matched",
                  native_core="matched", gpu="not_checked")
    if not args.skip_gpu_check:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and container GPU access; CPU checks alone do not prove acceleration.")
        os.environ["LIFERNEL_INFERENCE_BACKEND"] = "opendde_kernel"
        from opendde_kernel.native_preflight import validate_selected_native_runtime
        validate_selected_native_runtime("inference")
        from opendde_kernel.ops.cuda_library import load_cuda_library
        load_cuda_library()
        # Execute a real bundled operator, not merely an import or a Torch fallback.
        x = torch.randn((1, 64, 4, 8), device="cuda", dtype=torch.bfloat16).permute(0, 2, 3, 1)
        weight = torch.ones(64, device="cuda", dtype=torch.float32)
        bias = torch.zeros_like(weight)
        y, _, _ = torch.ops.lifernel.channel_major_layer_norm_forward(x, weight, bias, 1e-5)
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise RuntimeError("Bundled CUDA LayerNorm smoke check failed")
        reference = torch.nn.functional.layer_norm(x.float(), (64,), weight, bias, 1e-5)
        if not torch.allclose(y.float(), reference, atol=0.025, rtol=0.02):
            raise RuntimeError("Bundled CUDA LayerNorm does not match the FP32 reference within the BF16 smoke tolerance")
        torch.cuda.synchronize()
        result.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                      cuda_operator="executed_and_finite")
    print("OPENDDE_INSTALL_CHECK=" + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print("Installation check failed: " + str(error), file=sys.stderr)
        raise SystemExit(1)
