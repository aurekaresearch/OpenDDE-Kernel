"""Build the runtime kernel signatures without a CUDA device."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch
import triton
from ode_portable import kernels
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def variants():
    for dtype in ("*bf16", "*fp32"):
        yield kernels.quant_rows, [dtype, "*i8", "*fp32"], (512, 512), 3
    for width in (512, 2048):
        yield (
            kernels.project,
            ["*i8", "*i8", "*fp32", "*fp32", "*bf16", "i32"],
            (width, 512, 128, 128, 64),
            3,
        )
    for tm in (True, False):
        yield (
            kernels.paired,
            ["*i8", "*i8", "*fp32", "*fp32", "*bf16", "i32", "i32", "i32"],
            (1024 if tm else 2048, 512, tm, 128, 64, 64),
            3,
        )
    for tm, width in ((True, 1024), (False, 1024), (False, 2048)):
        yield (
            kernels.paired,
            ["*bf16", "*bf16", "constexpr", "constexpr", "*bf16", "i32", "i32", "i32"],
            (width, 512, tm, 64, 64, 32),
            3,
        )
    yield (
        kernels.column_norm,
        ["*bf16", "*bf16", "*bf16", "*bf16", "i32", "i32"],
        (512, 1e-5, 16),
        2,
    )
    for h in (2, 16):
        yield (
            kernels.triangle,
            ["*bf16", "*bf16", "*i32", "*bf16", "i32", "i32"],
            (h, 32, 64, 64),
            2,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--emit", type=Path, help="new directory for raw offline CUBIN files"
    )
    args = parser.parse_args()
    if args.emit:
        args.emit.mkdir()
    from ode_portable.cuda_attention import compile_image

    cuda_images = []
    rows = []
    for sm in (80, 90, 100, 120):
        image = compile_image(sm)
        cuda_images.append(
            dict(sm=sm, sha256=hashlib.sha256(image).hexdigest(), size=len(image))
        )
        if args.emit:
            (args.emit / f"sm{sm}_attention.cubin").write_bytes(image)
        for func, types, const, stages in variants():
            names = func.arg_names
            sig = dict(zip(names, types + ["constexpr"] * len(const), strict=True))
            attrs = {
                (i,): [["tt.divisibility", 16]]
                for i, typ in enumerate(types)
                if typ.startswith("*")
            }
            src = ASTSource(
                func,
                signature=sig,
                constexprs={
                    **dict(zip(names[len(types) :], const)),
                    **{names[i]: None for i, v in enumerate(types) if v == "constexpr"},
                },
                attrs=attrs,
            )
            obj = triton.compile(
                src,
                target=GPUTarget("cuda", sm, 32),
                options={"num_warps": 4, "num_stages": stages},
            )
            elf = obj.asm["cubin"]
            binary = f"sm{sm}_{len(rows):02}_{func.__name__}.cubin"
            if args.emit:
                (args.emit / binary).write_bytes(elf)
            flags = struct.unpack_from("<I", elf, 48)[0]
            if not (
                elf[:4] == b"\x7fELF"
                and int.from_bytes(elf[18:20], "little") == 190
                and (
                    flags & 255 == sm or (flags & 255 == 2 and (flags >> 8) & 255 == sm)
                )
                and f".target sm_{sm}" in obj.asm["ptx"]
                and obj.metadata.shared <= 98304
            ):
                raise RuntimeError((sm, flags, obj.metadata.shared))
            ptx = obj.asm["ptx"]
            if (
                func in (kernels.project, kernels.paired)
                and types[0] == "*i8"
                and (".s32.s8.s8" not in ptx or "cvt.rn.bf16" not in ptx)
            ):
                raise RuntimeError(
                    "INT8 MMA or BF16 round-to-nearest instruction missing"
                )
            if func is kernels.triangle and ".bf16" not in ptx:
                raise RuntimeError("missing BF16")
            rows.append(
                {
                    "round_bf16": "cvt.rn.bf16" in ptx,
                    "sm": sm,
                    "binary": binary,
                    "name": func.__name__,
                    "types": types,
                    "constants": const,
                    "size": len(elf),
                    "shared": obj.metadata.shared,
                    "flags": flags,
                    "sha256": hashlib.sha256(elf).hexdigest(),
                    "mma": [
                        l.strip()[:130]
                        for l in ptx.splitlines()
                        if any(s in l for s in ("mma.sync", "tcgen05.mma", "wgmma.mma"))
                    ][:1],
                }
            )
            print(sm, func.__name__, len(elf), file=sys.stderr)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "triton": triton.__version__,
                "gpu_executed": False,
                "kernels": hashlib.sha256(
                    Path(kernels.__file__).read_bytes()
                ).hexdigest(),
                "rows": rows,
                "cuda_images": cuda_images,
            }
        )
    )


if __name__ == "__main__":
    main()
