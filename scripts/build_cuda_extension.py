#!/usr/bin/env python3
"""Developer/release build for the AOT OpenDDE-Kernel CUDA shared library."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def cxx_standard(torch_version: str) -> str:
    """Match ATen's compiler requirement; do not alter kernel math flags."""
    pieces = torch_version.split('+', 1)[0].split('.')
    version = (int(pieces[0]), int(pieces[1]))
    return '-std=c++20' if version >= (2, 15) else '-std=c++17'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core-only", action="store_true",
                        help="Build the inference core only, without optional projection/backward companions")
    parser.add_argument(
        "--projection-output",
        type=Path,
        help=(
            "companion direct-QKV library; defaults to "
            "<output-dir>/lifernel_head_major_projection.so"
        ),
    )
    parser.add_argument(
        "--flash-backward-output",
        type=Path,
        help=(
            "companion BF16 D32 pair-bias backward library; defaults to "
            "<output-dir>/lifernel_flash_pair_bias.so"
        ),
    )
    parser.add_argument(
        "--flash-forward-output",
        type=Path,
        help=(
            "companion Apache-2.0 SM80 D32 Triangle Attention forward; "
            "defaults to <output-dir>/triattn_sm80_ext_32.so"
        ),
    )
    parser.add_argument(
        "--skip-flash-backward",
        action="store_true",
        help="build only the core and projection libraries",
    )
    parser.add_argument(
        "--cuda-arch",
        default="8.0",
        help=(
            "CUDA arch for the current OpenDDE-Kernel-owned SM80 kernels. Other GPU architectures require separate qualification."
        ),
    )
    parser.add_argument(
        "--cutlass-include",
        type=Path,
        default=Path("/opt/pytorch/pytorch/third_party/cutlass/include"),
    )
    parser.add_argument(
        "--projection-arch",
        default="8.0",
        help=(
            "CUDA arch used for the CUTLASS SM80 projection companion. "
            "Other GPU architectures require separate qualification."
        ),
    )
    parser.add_argument(
        "--portable-libstdcxx",
        action="store_true",
        help=(
            "link the C++ runtime into the release libraries so a wheel built "
            "in the NVIDIA development container also loads on older "
            "manylinux-compatible libstdc++ installations"
        ),
    )
    args = parser.parse_args()
    standard = cxx_standard(torch.__version__)
    root = Path(__file__).resolve().parents[1]
    portable_ldflags = (
        ["-static-libstdc++", "-static-libgcc"]
        if args.portable_libstdcxx
        else []
    )
    args.build_dir.mkdir(parents=True, exist_ok=True)
    caller_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        os.environ["TORCH_CUDA_ARCH_LIST"] = args.cuda_arch
        built = Path(
            load(
                name="lifernel_cuda",
                sources=[
                    str(root / "src/opendde_kernel/csrc/fusion/pair_gate.cpp"),
                    str(root / "src/opendde_kernel/csrc/fusion/projection_cast.cpp"),
                    str(root / "src/opendde_kernel/csrc/fusion/inplace_projection.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/pair_gate.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/channel_major_layer_norm.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/sigmoid_multiply.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/bias_softmax.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/softmax_backward.cu"),
                    str(root / "src/opendde_kernel/csrc/fusion/softmax_pv.cu"),
                    str(root / "src/opendde_kernel/csrc/trimul/packed_dual_projection.cu"),
                    str(root / "src/opendde_kernel/csrc/triatt/bioir_backward.cu"),
                    str(root / "src/opendde_kernel/csrc/triatt/native_forward.cu"),
                    str(root / "src/opendde_kernel/csrc/triatt/dual_mainloop.cu"),
                ],
                extra_cflags=["-O3", standard],
                extra_cuda_cflags=[
                    "-O3",
                    "-lineinfo",
                    standard,
                    "--extended-lambda",
                ],
                extra_ldflags=portable_ldflags,
                build_directory=str(args.build_dir),
                is_python_module=False,
                verbose=True,
            )
        )
    finally:
        if caller_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = caller_arch
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, args.output)
    if args.core_only:
        print(args.output)
        return
    projection_output = args.projection_output or args.output.with_name(
        "lifernel_head_major_projection.so"
    )
    projection_build_dir = args.build_dir / "head_major_projection"
    projection_build_dir.mkdir(parents=True, exist_ok=True)
    previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        os.environ["TORCH_CUDA_ARCH_LIST"] = args.projection_arch
        projection = Path(
            load(
                name="lifernel_head_major_projection_ext",
                sources=[
                    str(root / "src/opendde_kernel/csrc/triatt/head_major_projection.cu")
                ],
                extra_include_paths=[str(args.cutlass_include)],
                extra_cflags=["-O3", standard],
                extra_cuda_cflags=[
                    "-O3",
                    standard,
                    "-lineinfo",
                    "--ftz=false",
                    "--prec-div=true",
                    "--ptxas-options=-v",
                ],
                extra_ldflags=portable_ldflags,
                build_directory=str(projection_build_dir),
                is_python_module=False,
                verbose=True,
            )
        )
    finally:
        if previous_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
    projection_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(projection, projection_output)
    flash_backward = None
    flash_backward_output = args.flash_backward_output or args.output.with_name(
        "lifernel_flash_pair_bias.so"
    )
    if not args.skip_flash_backward:
        flash_source_root = (
            root / "research/third_party/flash-attn-source-v1/flash_attn/src"
        )
        flash_build_dir = args.build_dir / "flash_pair_bias_backward"
        flash_build_dir.mkdir(parents=True, exist_ok=True)
        previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        try:
            os.environ["TORCH_CUDA_ARCH_LIST"] = args.cuda_arch
            flash_backward = Path(
                load(
                    name="lifernel_flash_pair_bias",
                    sources=[
                        str(
                            root
                            / "research/native_bioir_backward/flash_pair_bias_api.cpp"
                        ),
                        str(flash_source_root / "flash_fwd_hdim32_bf16_sm80.cu"),
                        str(flash_source_root / "flash_bwd_hdim32_bf16_sm80.cu"),
                    ],
                    extra_include_paths=[
                        str(flash_source_root),
                        str(args.cutlass_include),
                    ],
                    extra_cflags=[
                        "-O3",
                        standard,
                        "-DLIFERNEL_FLASH_LIBRARY_NAMESPACE=lifernel_flash_pair_bias",
                    ],
                    extra_cuda_cflags=[
                        "-O3",
                        "-lineinfo",
                        standard,
                        "--ptxas-options=-v",
                        "-U__CUDA_NO_HALF_OPERATORS__",
                        "-U__CUDA_NO_HALF_CONVERSIONS__",
                        "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                        "--expt-relaxed-constexpr",
                        "--expt-extended-lambda",
                        "--use_fast_math",
                    ],
                    extra_ldflags=portable_ldflags,
                    build_directory=str(flash_build_dir),
                    is_python_module=False,
                    verbose=True,
                )
            )
        finally:
            if previous_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
        flash_backward_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(flash_backward, flash_backward_output)
    flash_forward_output = args.flash_forward_output or args.output.with_name(
        "triattn_sm80_ext_32.so"
    )
    flash_forward_build_dir = args.build_dir / "flashpairformer_sm80_forward"
    flash_forward_build_dir.mkdir(parents=True, exist_ok=True)
    public_forward_root = root / "src/opendde_kernel/_vendor/flashpairformer_sm80/csrc"
    previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    try:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
        loaded_flash_forward = load(
                name="triattn_sm80_ext_32",
                sources=[
                    str(public_forward_root / "sm80_binding.cu"),
                    str(public_forward_root / "inst_d32.cu"),
                ],
                extra_include_paths=[str(public_forward_root)],
                extra_cflags=["-O3", standard, "-DTS_HAVE_D32"],
                extra_cuda_cflags=[
                    "-O3",
                    standard,
                    "-gencode",
                    "arch=compute_80,code=sm_80",
                    "--expt-relaxed-constexpr",
                    "-lineinfo",
                    "-Xptxas",
                    "-v",
                    "-DNDEBUG",
                    "-DTS_HAVE_D32",
                ],
                extra_ldflags=portable_ldflags,
                build_directory=str(flash_forward_build_dir),
                is_python_module=True,
                verbose=True,
            )
        # ``torch.utils.cpp_extension.load`` returns the imported module for
        # Python extensions (and a path for non-Python libraries).  Older
        # PyTorch releases happened to return a path-like value here; accept
        # both contracts so release builds remain valid across the six
        # supported runtime cells.
        flash_forward = Path(
            getattr(loaded_flash_forward, "__file__", loaded_flash_forward)
        )
    finally:
        if previous_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
    flash_forward_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(flash_forward, flash_forward_output)
    print(
        json.dumps(
            {
                "built": str(built),
                "output": str(args.output),
                "projection_built": str(projection),
                "projection_output": str(projection_output),
                "flash_backward_built": (
                    str(flash_backward) if flash_backward is not None else None
                ),
                "flash_backward_output": (
                    str(flash_backward_output) if flash_backward is not None else None
                ),
                "flash_forward_built": str(flash_forward),
                "flash_forward_output": str(flash_forward_output),
            }
        )
    )


if __name__ == "__main__":
    main()
