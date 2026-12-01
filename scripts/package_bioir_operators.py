"""Repackage unchanged BioIR operators with the tested OpenDDE dependency profile.

This is not an upstream BioIR release or its model/service distribution.
Source/resource payloads and upstream license files are preserved byte for byte;
only distribution metadata, entry points and RECORD change.
"""
import argparse
import base64
import csv
import email.parser
import hashlib
import io
import json
import zipfile
from pathlib import Path

VERSION = "0.2.1+opendde1"
DEPENDENCIES = [
    "torch==2.15.0+cu132", "triton==3.9.0", "cuda-python==13.4.4",
    "cuequivariance==0.13.0", "cuequivariance-torch==0.13.0",
    "cuequivariance-ops-cu13==0.13.0", "cuequivariance-ops-torch-cu13==0.13.0",
    "nvidia-cudnn-frontend==1.23.0", "nvidia-cutlass-dsl[cu13]==4.8.1",
    "apache-tvm-ffi==0.1.15.post2", "einops==0.8.2", "huggingface_hub==2.4.0",
    "lru-dict==1.4.1", "biopython==1.88", "biotite==1.6.0", "gemmi==0.7.5",
    "rdkit==2025.9.3", "scipy==1.18.1", "PyYAML>=6,<7", "pydantic>=2,<3",
]


def repack(source, output, profile=None):
    if output.exists():
        raise ValueError("Output already exists")
    original_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    with zipfile.ZipFile(source) as archive:
        files = {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}
    metadata_name, = [n for n in files if n.endswith(".dist-info/METADATA")]
    version = VERSION if profile is None else "0.2.1+opendde" + profile
    requirements = list(DEPENDENCIES)
    if profile in {"cu12", "cu13"}:
        torch_version, triton_version = (("2.11.0+cu128", "3.6.0") if profile == "cu12"
                                         else ("2.12.0+cu130", "3.7.0"))
        requirements = [("torch==" + torch_version) if r.startswith("torch==")
                        else ("triton==" + triton_version) if r.startswith("triton==")
                        else "cuda-python==12.9.4" if profile == "cu12" and r.startswith("cuda-python==")
                        else r.replace("-cu13==", "-" + profile + "==")
                        if r.startswith("cuequivariance-ops") else r for r in requirements]
    elif profile is not None:
        raise ValueError("Unknown BioIR operator dependency profile")
    old = metadata_name.rsplit("/", 1)[0]
    wheel_tag = email.parser.BytesParser().parsebytes(files[old + "/WHEEL"])["Tag"]
    if not output.name.endswith("-" + wheel_tag + ".whl"):
        raise ValueError("Output filename must preserve the upstream binary ABI tag")
    new = "bionemo_ir-" + version + ".dist-info"
    metadata = email.parser.BytesParser().parsebytes(files[metadata_name])
    if metadata["Name"].replace("_", "-").lower() != "bionemo-ir" or metadata["Version"] != "0.2.1":
        raise ValueError("Expected the upstream bionemo-ir 0.2.1 wheel")
    del metadata["Version"]
    metadata["Version"] = version
    for header in ("Requires-Dist", "Provides-Extra"):
        if header in metadata:
            del metadata[header]
    for requirement in requirements:
        metadata["Requires-Dist"] = requirement
    del metadata["Summary"]
    metadata["Summary"] = "BioIR operators: unchanged upstream code with the OpenDDE runtime dependency profile"
    payload_hashes = {n: hashlib.sha256(p).hexdigest() for n, p in files.items()
                      if not n.startswith(old + "/")}
    result = {n: p for n, p in files.items() if not n.startswith(old + "/")}
    for n, p in files.items():
        if n.startswith(old + "/") and n.rsplit("/", 1)[-1] not in {
            "METADATA", "RECORD", "entry_points.txt", "RECORD.jws", "RECORD.p7s"}:
            result[new + n[len(old):]] = p
    result[new + "/METADATA"] = metadata.as_bytes()
    receipt = dict(upstream_version="0.2.1", upstream_wheel_sha256=original_sha,
                   distribution_version=version, scope="OpenDDE operator use only; no BioIR model/service CLI",
                   changes="Dependency metadata and entry points only; all source/resources unchanged",
                   payload_sha256=payload_hashes)
    result[new + "/OPENDDE_RUNTIME.json"] = (json.dumps(receipt, indent=2, sort_keys=True)+"\n").encode()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for n, p in sorted(result.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(p).digest()).decode().rstrip("=")
        writer.writerow([n, "sha256=" + digest, len(p)])
    writer.writerow([new + "/RECORD", "", ""])
    result[new + "/RECORD"] = record.getvalue().encode()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for n, p in sorted(result.items()):
            info = zipfile.ZipInfo(n, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, p)
    with zipfile.ZipFile(output) as archive:
        assert all(hashlib.sha256(archive.read(n)).hexdigest() == h for n, h in payload_hashes.items())
    return dict(upstream_sha256=original_sha, sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                unchanged_payload_files=len(payload_hashes), filename=output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("cu12", "cu13"))
    args = parser.parse_args()
    print(json.dumps(repack(args.source, args.output, args.profile)))
