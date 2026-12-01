#!/usr/bin/env python3
"""Write the exact runtime contract packaged with one native OpenDDE-Kernel wheel."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-arch", action="append", default=["8.0"])
    parser.add_argument("--build-toolkit")
    args = parser.parse_args()

    import torch

    contract = {
        "schema_version": 1,
        "python": f"{platform.python_version_tuple()[0]}.{platform.python_version_tuple()[1]}",
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cuda_build_toolkit": args.build_toolkit,
        "gpu_arches": sorted(set(args.gpu_arch)),
        "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
