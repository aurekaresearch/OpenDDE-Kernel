"""Package an existing qualified native core without changing its binary ABI."""
import argparse
import base64
import csv
import hashlib
import io
import json
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

# This member path is part of the existing native ABI, not the public project name.
NATIVE_CORE_MEMBER = "opendde_kernel/lib/lifernel_cuda.so"
ABI_MANIFEST_MEMBER = "opendde_kernel/native_abi.json"
WHEEL_TAG = "cp314-cp314-linux_x86_64"


def assemble(python_wheel, native_wheel, output):
    with ZipFile(python_wheel) as archive:
        members = {path: archive.read(path) for path in archive.namelist() if not path.endswith("/")}
    dist_info, = {path.split("/")[0] for path in members if path.endswith(".dist-info/METADATA")}
    with ZipFile(native_wheel) as archive:
        for path in (NATIVE_CORE_MEMBER, ABI_MANIFEST_MEMBER):
            members[path] = archive.read(path)
    abi = json.loads(members[ABI_MANIFEST_MEMBER])
    if (abi["python"], abi["torch"], abi["cuda_runtime"]) != ("3.14", "2.15.0+cu132", "13.2"):
        raise ValueError("Only the qualified standalone ABI may be repackaged")
    if hashlib.sha256(members[NATIVE_CORE_MEMBER]).hexdigest() != abi["core_sha256"]:
        raise ValueError("Native core hash differs")
    version = BytesParser().parsebytes(members[f"{dist_info}/METADATA"])["Version"]
    filename = f"opendde_kernel-{version}-{WHEEL_TAG}.whl"
    if output.name != filename:
        raise ValueError("Output filename must match current version and qualified ABI: " + filename)
    members[f"{dist_info}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: OpenDDE-Kernel standalone assembler\n"
        f"Root-Is-Purelib: false\nTag: {WHEEL_TAG}\n"
    ).encode()
    record_path = f"{dist_info}/RECORD"
    members.pop(record_path, None)
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for path, content in sorted(members.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        writer.writerow((path, "sha256=" + digest, str(len(content))))
    writer.writerow((record_path, "", ""))
    members[record_path] = record.getvalue().encode()
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for path, content in sorted(members.items()):
            archive.writestr(path, content)
    return filename


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python_wheel", type=Path)
    parser.add_argument("native_wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(assemble(args.python_wheel, args.native_wheel, args.output))
