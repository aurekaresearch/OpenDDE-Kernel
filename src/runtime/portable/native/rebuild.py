"""Regenerate the OpenDDE device images. No device or checkpoint required."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import runpy
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
root = HERE.parents[1] / "a800/native"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def need(b, msg):
    if not b:
        raise ValueError(msg)


NAME = "_local_pair_bias_attention_kernel"


def parse(b):
    assert b[:4] == b"\x7fELF" and int.from_bytes(b[18:20], "little") == 190
    o = struct.unpack_from("<Q", b, 40)[0]
    sz, k, ss = struct.unpack_from("<HHH", b, 58)

    def sec(i):
        return struct.unpack_from("<IIQQQQIIQQ", b, o + sz * i)

    base = sec(ss)[4]
    info = {}
    sizes = {}
    slots = []
    for i in range(k):
        s = sec(i)
        name = b[base + s[0] :].split(b"\0")[0].decode()
        info[name] = b[s[4] : s[4] + s[5]]
        sizes[name] = s[5]
    names = sorted(n[6:] for n in info if n.startswith(".text.") and sizes[n[0:]])
    assert len(names) == 1
    n = names[0]
    z = info[".nv.info." + n]
    i = 0
    while i < len(z):
        f, a, l = struct.unpack_from("<BBH", z, i)
        i += 4
        if a in [23, 25, 16]:
            slots.append((a, l, z[i : i + l].hex() if f == 4 else ""))
        if f == 4:
            i += l
    assert i == len(z) and slots
    flags = struct.unpack_from("<I", b, 48)[0]
    return dict(
        sm=flags & 255 if flags & 255 not in (2, 4) else (flags >> 8) & 255,
        entry=n,
        abi=sorted(slots),
        static_shared=sizes.get(".nv.shared." + n, 0),
    ), info.get(".nv_debug_ptx_txt")


def ptx(s, idx):
    # Positive attrs are exact: bit 0 A, bit 1 ceil(A/32). All threads take the same test.
    bits = idx - 149
    need(bits in (1, 2, 3), "alignment member")
    name = NAME + "_" + str(idx)
    mark = "$L__func_begin0:"
    gate = f""".reg .b32 %a_len, %w_len, %a_mod, %w_mod;
.reg .pred %a_bad, %w_bad, %wrong;
ld.param.u32 %a_len, [{name}_param_7];
ld.param.u32 %w_len, [{name}_param_8];
and.b32 %a_mod, %a_len, 15;
and.b32 %w_mod, %w_len, 15;
setp.{"ne" if bits & 1 else "eq"}.u32 %a_bad, %a_mod, 0;
setp.{"ne" if bits & 2 else "eq"}.u32 %w_bad, %w_mod, 0;
or.pred %wrong, %a_bad, %w_bad;
@%wrong trap;
"""
    need(s.count(mark) == 1, "entry")
    t = s.replace(NAME, name).replace(mark, gate + mark)
    need(t.replace(gate, "").replace(name, NAME) == s, "non-prologue change")
    return t


HEADERS = [
    "engine/large-medium/pair_add_image.inc",
    "operators/large-medium/range_driver.inc",
    "operators/large-medium/range_images.inc",
]
ARRAY = r"unsigned char (\w+)\[\]\s*=\s*\{([\d\s,]+)\}"


def inventory():
    assets = json.loads((root / "core/assets.json").read_bytes())
    for name, h in assets.items():
        data = (root / "assets" / name).read_bytes()
        need(sha(data) == h, name)
        if name.endswith(".cubin"):
            yield name, data
    for header in HEADERS:
        for n, b in re.findall(ARRAY, (root / "core" / header).read_text()):
            d = bytes(map(int, re.findall(r"\d+", b)))
            yield n + "_" + sha(d)[:12] + ".cubin", d


def compatible(old, new, sm, entry):
    # NVRTC 13 marks global pointers in Blackwell objects. Only allow
    # this descriptor change on known pointer arguments. Scalar tags,
    # parameter offsets, lengths, block sizes and count must still match.
    pointers = {
        "pair_add": 3,
        "direct61": 3,
        "natural_k": 3,
        "natural_bias": 2,
        "quant25": 4,
        "tm115": 5,
        "mm115_512": 5,
        "pt25": 5,
    }
    if old == new:
        return True
    if sm not in (100, 120) or entry not in pointers:
        return False

    def normalize(slot):
        tag, size, val = slot
        if (
            tag == 23
            and size == 12
            and val.endswith("00f52100")
            and int.from_bytes(bytes.fromhex(val)[4:6], "little") < pointers[entry]
        ):
            val = val[:-8] + "00f02100"
        return tag, size, val

    return old == [normalize(t) for t in new]


def cuda_source(entry, sm):
    """Return the exact translation unit for the requested projection pipeline."""
    if sm == 90 and entry in ("tm115", "mm115_512", "pt25"):
        return f"#define BUILD_{entry}\n".encode() + (HERE / "sm90_int8.cu").read_bytes()
    text = (HERE / (entry + ".cu")).read_text()
    if sm == 120 and entry in ("tm115", "mm115_512", "pt25"):
        # Two operands in flight, three disjoint pages, same eight K tiles.
        # The existing CTA barrier retires all reads before page reuse.
        for old, new in (
            ("(page&3)", "(page%3)"),
            ("(st&3)", "(st%3)"),
            ("st<3;", "st<2;"),
            ('if(st<6)asm volatile("cp.async.wait_group 2;":::"memory");\n'
             '        else if(st==6)', "if(st<7)"),
            ("if(st<5)feed25(base,st+3", "if(st<6)feed25(base,st+2"),
        ):
            need(text.count(old) == 1, (entry, old))
            text = text.replace(old, new)
    return text.encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--sm",
        type=int,
        nargs="+",
        choices=(80, 90, 100, 120),
        default=[80, 90, 100, 120],
    )
    a = ap.parse_args()
    import sys
    import torch  # Load bundled CUDA dependencies before NVRTC.

    need(
        torch.version.cuda and torch.version.cuda.startswith("13."),
        "CUDA 13 PyTorch required",
    )
    import triton

    if not os.environ.get("OPENDDE_NVRTC"):
        paths = [
            Path(p) / "nvidia/cu13/lib/libnvrtc.so.13"
            for p in sys.path
            if Path(p).is_absolute()
        ]
        os.environ["OPENDDE_NVRTC"] = str(
            next((p for p in paths if p.is_file()), "libnvrtc.so.13")
        )

    bindir = Path(triton.__file__).parent / "backends/nvidia/bin"
    nv = Path(os.environ.get("PTXAS_PATH", bindir / "ptxas-blackwell"))
    if not nv.exists():
        nv = Path(shutil.which("ptxas") or bindir / "ptxas")
    need(nv.is_file(), "CUDA 13 ptxas required")
    gen = runpy.run_path(str(root / "kernels/attention/generate.py"))["build"]
    orig = dict(inventory())
    need(len(orig) == 86, "source inventory")
    base = (
        parse(orig["ta_23.cubin"])[1]
        .replace(b"\0", b"\n")
        .decode("ascii")
        .split(".section\t.debug_abbrev")[0]
        .strip()
        + "\n"
    )
    a.out.mkdir()

    original_sources = {v["cubin"]: v["source"] for v in json.loads((root/"kernels/attention/identity.json").read_bytes())["kernels"].values()}

    def job(item):
        sm, name = item
        d = orig[name]
        before, src = parse(d)
        need(before["sm"] == 80, name)
        entry = before["entry"]
        dest = a.out / str(sm) / name
        if sm == 80:
            # Keep the approved SM80 instruction stream, including embedded images.
            dest.write_bytes(d)
            return dict(sm=sm, file=name, kind="pinned", entry=entry,
                        original=sha(d), source=original_sources.get(sha(d),sha(d)), sha256=sha(d), size=len(d),
                        static_shared=before["static_shared"], abi=before["abi"])
        kind = "ptx"
        if name in ["ta_150.cubin", "ta_151.cubin", "ta_152.cubin"]:
            src = ptx(base, int(name[3:6])).encode()
            kind = "alignment"
        if src:
            src = src.replace(b"\x00", b"\n")
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "k.ptx"
                p.write_bytes(src)
                subprocess.run(
                    [nv, f"-arch=sm_{sm}", p, "-o", dest], check=True, timeout=90
                )
        else:
            kind = "cuda"
            if entry in ("natural_bias", "natural_k"):
                src = (
                    root
                    / "kernels/attention"
                    / ("pack.cu" if entry == "natural_bias" else "core.cu")
                ).read_bytes()
                if name.startswith("short195_"):
                    need(src.count(b"blockcopy(ad+dest*4,start);") == 2, "tail")
                    src = src.replace(
                        b"blockcopy(ad+dest*4,start);",
                        b"tailcopy(ad+dest*4,x,n,0,tid);",
                    )
            else:
                need(
                    entry
                    in (
                        "pair_add",
                        "direct61",
                        "quant25",
                        "pt25",
                        "tm115",
                        "mm115_512",
                    ),
                    entry,
                )
                src = cuda_source(entry, sm)
            if sm == 90 and entry in ("tm115", "mm115_512", "pt25"):
                # Hopper warpgroup operations require the architecture-specific
                # code target. This tool runs only when regenerating images.
                compiler = os.environ.get("NVCC") or shutil.which("nvcc")
                need(compiler, "CUDA 13 nvcc required for SM90a INT8")
                with tempfile.TemporaryDirectory() as work:
                    path = Path(work) / (entry + ".cu")
                    path.write_bytes(src)
                    subprocess.run(
                        [compiler, "-arch=sm_90a", "--cubin", "-Xptxas=-v",
                         "-o", dest, path], check=True, timeout=90
                    )
            else:
                dest.write_bytes(gen(src))
        new = dest.read_bytes()
        after, _ = parse(new)
        need(
            after["sm"] == sm
            and before["entry"] == after["entry"]
            and compatible(before["abi"], after["abi"], sm, entry),
            (name, sm, before, after),
        )
        return dict(
            sm=sm,
            file=name,
            kind=kind,
            entry=entry,
            original=sha(d),
            source=sha(src),
            sha256=sha(new),
            size=len(new),
            static_shared=after["static_shared"],
            abi=after["abi"],
        )

    rows = []
    for sm in a.sm:
        (a.out / str(sm)).mkdir()
        gen.__globals__["OPTIONS"] = (
            f"--gpu-architecture=sm_{sm}".encode(),
            b"--std=c++17",
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows += list(ex.map(job, [(sm, n) for n in orig]))
        print(sm, "72 standalone + 14 embedded verified", flush=True)
    (a.out / "images.json").write_text(
        json.dumps(
            dict(rows=rows, ptxas=sha(nv.read_bytes()), gpu_executed=False), indent=1
        ) + "\n"
    )


if __name__ == "__main__":
    main()
