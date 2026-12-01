"""Build CUDA-family companion wheels for the six explicit inference ABIs."""
import argparse
import base64
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_wheel(core, output, cell, version):
    module = "opendde_kernel_native_" + cell["id"].split("-")[1]
    distribution = module
    python_tag = "cp" + cell["python"].replace(".", "")
    tag = python_tag + "-" + python_tag + "-linux_x86_64"
    info = distribution + "-" + version + ".dist-info"
    contract = dict(python=cell["python"], torch=cell["torch"], cuda_runtime=cell["cuda"],
                    gpu_arches=["8.0", "9.0"], core_sha256=hashlib.sha256(core).hexdigest())
    files = {
        module + "/__init__.py": b'"""Native CUDA companion. Loaded by opendde_kernel, not by direct import."""\n',
        module + "/lifernel_cuda.so": core,
        module + "/native_abi.json": (json.dumps(contract, indent=2)+"\n").encode(),
        info + "/WHEEL": ("Wheel-Version: 1.0\nGenerator: OpenDDE-Kernel\nRoot-Is-Purelib: false\nTag: " + tag + "\n").encode(),
        info + "/METADATA": ("Metadata-Version: 2.4\nName: " + cell["native_package"]
            + "\nVersion: " + version + "\nSummary: Matched OpenDDE-Kernel inference CUDA core\n"
            + "Requires-Python: ==" + cell["python"] + ".*\nLicense-Expression: Apache-2.0\n"
            + "Requires-Dist: OpenDDE-kernel==" + version + "\nRequires-Dist: torch=="
            + cell["torch"].split("+")[0] + "\nRequires-Dist: triton==" + cell["triton"] + "\n\n"
            + "Inference core only. This wheel is bound to the Torch/CUDA ABI in native_abi.json.\n").encode(),
    }
    for name in ("LICENSE", "NOTICE"):
        files[info + "/licenses/" + name] = (ROOT/name).read_bytes()
    for path in (ROOT/"licenses").glob("*"):
        if path.is_file():
            files[info + "/licenses/" + path.name] = path.read_bytes()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, content in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        writer.writerow([name, "sha256=" + digest, len(content)])
    writer.writerow([info + "/RECORD", "", ""])
    files[info + "/RECORD"] = record.getvalue().encode()
    target = output / (distribution + "-" + version + "-" + tag + ".whl")
    if target.exists():
        raise ValueError("Output already exists: " + str(target))
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    return dict(cell=cell["id"], filename=target.name,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(), core=contract["core_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--family", choices=("cu12", "cu13"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    matrix = json.loads((ROOT/"packaging/inference-six.json").read_text())
    cells = [r for r in matrix["cells"] if r["id"].endswith(args.family)]
    if torch.__version__ != cells[0]["torch"] or torch.version.cuda != cells[0]["cuda"]:
        raise RuntimeError("Build the companion inside its declared Torch/CUDA runtime")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [make_wheel(args.core.read_bytes(), args.output, cell, matrix["kernel_version"]) for cell in cells]
    print(json.dumps(rows, indent=2))
