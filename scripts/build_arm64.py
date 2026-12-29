"""Derive the ARM build from the unmodified public 1.0.0 wheel and its cross-built core."""
import argparse
from hashlib import sha256
import json
import runpy
from pathlib import Path
import zipfile

wheel_record = runpy.run_path(str(Path(__file__).with_name("wheel_record.py")))["wheel_record"]

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "packaging/arm64"
PUBLIC = "92f9b51f89601f28d117acf6226f8170a55299f4d80068bf53757b7e0df6849a"
NAME = "opendde_kernel-1.0.0-2armguard-py3-none-linux_aarch64.whl"
SO = "opendde_kernel/lib/lifernel_cuda.so"
DIST = "opendde_kernel-1.0.0.dist-info/"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def build(core, output, original):
    check(sha256(original.read_bytes()).hexdigest() == PUBLIC, "Public wheel changed")
    with zipfile.ZipFile(original) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    # Keep the archive version for this legacy ABI input, but do not bring
    # obsolete Python modules into the ARM overlay.
    version_path = "opendde_kernel/_version.py"
    archived_version = files[version_path]
    assembler = runpy.run_path(str(ROOT / "scripts/assemble_release_wheel.py"))
    assembler["refresh_python_sources"](files)
    files[version_path] = archived_version
    image = core.read_bytes()
    check(image[:6] == b"\x7fELF\x02\x01" and image[18:20] == b"\xb7\0", "Expected ARM64 ELF")
    link = json.loads(core.with_name("link.json").read_bytes())
    check(link["core"] == sha256(image).hexdigest(), "Cross-build digest mismatch")
    cfg = json.loads((ARM / "sources.json").read_bytes())
    h = sha256()
    for name in cfg["CORE_SOURCES"] + cfg["CORE_HEADERS"]:
        h.update(name.encode() + b"\0" + (ROOT / "src/opendde_kernel" / name).read_bytes())
    check(h.hexdigest() == link["source"], "Wrong native sources")
    files[SO] = image
    abi = "opendde_kernel/native_abi.json"
    info = json.loads(files[abi])
    info.update(cpu_arch="aarch64", core_sha256=link["core"], library=Path(SO).name)
    files[abi] = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    assembler["apply_arm_overlay"](files)
    meta = DIST + "METADATA"
    header, body = files[meta].split(b"\n\n", 1)
    files[meta] = header + b"\nRequires-Dist: torch==2.12.1+cu130\n\n" + body
    wheel = DIST + "WHEEL"
    files[wheel] = files[wheel].replace(b"Tag: py3-none-manylinux_2_34_x86_64",
                                      b"Build: 2armguard\nTag: py3-none-linux_aarch64")
    record = DIST + "RECORD"
    del files[record]
    files[record] = wheel_record(files, record, lineterminator="\n")
    output.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(output / NAME, "x") as dest:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name)
            item.external_attr = 0o100644 << 16
            dest.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(sha256((output / NAME).read_bytes()).hexdigest(), NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-wheel", type=Path, required=True, help="Original public 1.0.0 x86 wheel")
    args = parser.parse_args()
    build(args.core, args.output, args.base_wheel)
