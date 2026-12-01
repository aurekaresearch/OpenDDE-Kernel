"""Assemble the single PyPI Linux manylinux wheel from a pure-Python wheel and lifernel_cuda.so."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import struct
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

NATIVE_CORE_MEMBER = "opendde_kernel/lib/lifernel_cuda.so"
ABI_MANIFEST_MEMBER = "opendde_kernel/native_abi.json"
DEFAULT_PLATFORM_TAG = "manylinux_2_34_x86_64"
DEFAULT_MAX_GLIBCXX = (3, 4, 29)
DEFAULT_MAX_WHEEL_BYTES = 95 * 1024 * 1024


def _parse_manylinux_glibc(platform_tag: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", platform_tag)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _inspect_elf64_dynamic(core: bytes) -> tuple[list[str], list[str]] | None:
    """Parse ELF64 DT_NEEDED entries and undefined dynamic symbols, or None for stub ELF bytes."""
    if len(core) < 64 or core[:5] != b"\x7fELF\x02":
        return None
    e_shoff = struct.unpack_from("<Q", core, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", core, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return None
    if e_shoff + e_shnum * e_shentsize > len(core) or e_shstrndx >= e_shnum:
        return None
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", core, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr = sections[e_shstrndx]
    shstr_data = core[shstr[4] : shstr[4] + shstr[5]]

    def sname(idx: int) -> str:
        end = shstr_data.index(b"\x00", idx)
        return shstr_data[idx:end].decode("utf-8", "replace")

    sec_by_name = {sname(s[0]): s for s in sections}
    if ".dynamic" not in sec_by_name or ".dynstr" not in sec_by_name:
        return None
    dyn = sec_by_name[".dynamic"]
    dynstr = sec_by_name[".dynstr"]
    dynstr_data = core[dynstr[4] : dynstr[4] + dynstr[5]]

    def dstr(idx: int) -> str:
        end = dynstr_data.index(b"\x00", idx)
        return dynstr_data[idx:end].decode("utf-8", "replace")

    needed: list[str] = []
    for pos in range(dyn[4], dyn[4] + dyn[5], 16):
        tag, val = struct.unpack_from("<qQ", core, pos)
        if tag == 1:  # DT_NEEDED
            needed.append(dstr(val))
        elif tag == 0:
            break

    undef_syms: list[str] = []
    if ".dynsym" in sec_by_name:
        dynsym = sec_by_name[".dynsym"]
        for pos in range(dynsym[4], dynsym[4] + dynsym[5], 24):
            st_name, _st_info, _st_other, st_shndx, _st_val, _st_size = struct.unpack_from(
                "<IBBHQQ", core, pos
            )
            if st_shndx == 0 and st_name:
                undef_syms.append(dstr(st_name))
    return needed, undef_syms


def verify_elf_for_manylinux(
    core: bytes,
    platform_tag: str,
    *,
    max_glibcxx: tuple[int, int, int] = DEFAULT_MAX_GLIBCXX,
) -> None:
    """Verify lifernel_cuda.so is an ELF shared library with no Python ABI and compatible glibc/libstdc++."""
    if not core.startswith(b"\x7fELF"):
        raise ValueError("Expected an ELF shared library for lifernel_cuda.so")

    parsed = _inspect_elf64_dynamic(core)
    if parsed is not None:
        needed, undef_syms = parsed
        py_needed = [lib for lib in needed if lib.startswith("libpython")]
        if py_needed:
            raise ValueError(
                f"Native core links {', '.join(py_needed)}; cannot package as py3-none-{platform_tag}"
            )
        py_syms = [
            sym for sym in undef_syms if sym.startswith(("Py", "_Py", "pybind"))
        ]
        if py_syms:
            raise ValueError(
                "Native core references Python C-API symbols "
                f"({', '.join(py_syms[:5])}); cannot package as py3-none-{platform_tag}"
            )
    else:
        for forbidden in (b"libpython", b"PyInit_"):
            if forbidden in core:
                raise ValueError(
                    f"Native core references {forbidden.decode()}; cannot package as py3-none-{platform_tag}"
                )

    max_allowed = _parse_manylinux_glibc(platform_tag)
    if max_allowed is not None:
        versions = {
            (int(m.group(1)), int(m.group(2)))
            for m in re.finditer(rb"GLIBC_(\d+)\.(\d+)", core)
        }
        too_new = sorted(v for v in versions if v > max_allowed)
        if too_new:
            found = ", ".join(f"GLIBC_{maj}.{min_}" for maj, min_ in too_new)
            raise ValueError(
                f"Native core requires {found}, exceeding {platform_tag} "
                f"(max GLIBC_{max_allowed[0]}.{max_allowed[1]})"
            )

    glibcxx_versions = {
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for m in re.finditer(rb"GLIBCXX_(\d+)\.(\d+)\.(\d+)", core)
    }
    too_new_cxx = sorted(v for v in glibcxx_versions if v > max_glibcxx)
    if too_new_cxx:
        found = ", ".join(f"GLIBCXX_{a}.{b}.{c}" for a, b, c in too_new_cxx)
        raise ValueError(
            f"Native core requires {found}, exceeding max "
            f"GLIBCXX_{max_glibcxx[0]}.{max_glibcxx[1]}.{max_glibcxx[2]}"
        )


def assemble_release_wheel(
    python_wheel: Path,
    core_path: Path,
    abi_path: Path,
    output_dir: Path,
    *,
    platform_tag: str = DEFAULT_PLATFORM_TAG,
    max_wheel_bytes: int = DEFAULT_MAX_WHEEL_BYTES,
) -> Path:
    """Inject lifernel_cuda.so + native_abi.json into a pure-Python wheel with a PyPI manylinux tag."""
    core_bytes = core_path.read_bytes()
    verify_elf_for_manylinux(core_bytes, platform_tag)

    abi = json.loads(abi_path.read_text())
    core_sha = hashlib.sha256(core_bytes).hexdigest()
    if abi.get("core_sha256") and abi["core_sha256"] != core_sha:
        raise ValueError("native_abi.json core_sha256 does not match lifernel_cuda.so")
    abi.setdefault("core_sha256", core_sha)
    abi_bytes = (json.dumps(abi, indent=2, sort_keys=True) + "\n").encode()

    with ZipFile(python_wheel) as archive:
        members = {
            name: archive.read(name)
            for name in archive.namelist()
            if not name.endswith("/")
        }

    (dist_info,) = {
        name.split("/")[0] for name in members if name.endswith(".dist-info/METADATA")
    }
    metadata = BytesParser().parsebytes(members[f"{dist_info}/METADATA"])
    version = metadata["Version"]
    wheel_tag = f"py3-none-{platform_tag}"

    members[NATIVE_CORE_MEMBER] = core_bytes
    members[ABI_MANIFEST_MEMBER] = abi_bytes
    members[f"{dist_info}/WHEEL"] = (
        "Wheel-Version: 1.0\n"
        "Generator: OpenDDE-Kernel release assembler\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {wheel_tag}\n"
    ).encode()

    record_path = f"{dist_info}/RECORD"
    members.pop(record_path, None)
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for path, content in sorted(members.items()):
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(content).digest())
            .rstrip(b"=")
            .decode()
        )
        writer.writerow((path, "sha256=" + digest, str(len(content))))
    writer.writerow((record_path, "", ""))
    members[record_path] = record.getvalue().encode()

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"opendde_kernel-{version}-{wheel_tag}.whl"
    if target.exists():
        target.unlink()
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path, content in sorted(members.items()):
            info = ZipInfo(path, (1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o100755 if path.endswith(".so") else 0o100644) << 16
            archive.writestr(info, content)

    size_bytes = target.stat().st_size
    if max_wheel_bytes > 0 and size_bytes > max_wheel_bytes:
        raise ValueError(
            f"Assembled wheel {target.name} is {size_bytes / (1024 * 1024):.1f} MiB, "
            f"exceeding the {max_wheel_bytes / (1024 * 1024):.1f} MiB PyPI safety limit"
        )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-wheel", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--abi", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--platform-tag", default=DEFAULT_PLATFORM_TAG)
    parser.add_argument(
        "--max-wheel-mib",
        type=float,
        default=95.0,
        help="Fail if assembled wheel exceeds this size in MiB (PyPI default limit is 100 MiB).",
    )
    args = parser.parse_args(argv)

    target = assemble_release_wheel(
        args.python_wheel,
        args.core,
        args.abi,
        args.output_dir,
        platform_tag=args.platform_tag,
        max_wheel_bytes=int(args.max_wheel_mib * 1024 * 1024),
    )
    print(
        json.dumps(
            {
                "wheel": str(target),
                "filename": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "bytes": target.stat().st_size,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
