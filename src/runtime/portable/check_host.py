"""Validate installed CLI and cross-target planning on the actual host without CUDA."""

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
arch = platform.machine()
assert sys.platform == "linux" and arch in ("x86_64", "aarch64")
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    dest = d / "installed"
    subprocess.run(
        [sys.executable, "-B", root / "portable/install.py", "--dest", dest], check=True
    )
    inventory = json.loads((dest / "inventory.json").read_bytes())
    assert all(
        hashlib.sha256((dest / name).read_bytes()).hexdigest() == pin
        for name, pin in inventory.items()
    )
    legacy = (arch == "x86_64" and (root / "a800/binaries/manifest.json").is_file()
              and (root / "a800/native/fallback").is_dir())
    assert (dest / "native-a800/opendde-kernel").exists() == legacy
    for n in (127, 400, 799, 801, 1204):
        seq = "A" * n
        (d / "q.a3m").write_text(">query\n" + seq + "\n")
        job = d / "job.json"
        job.write_text(
            json.dumps(
                [
                    dict(
                        name="plan",
                        sequences=[
                            dict(
                                proteinChain=dict(
                                    sequence=seq,
                                    count=1,
                                    pairedMsaPath="q.a3m",
                                    unpairedMsaPath="q.a3m",
                                )
                            )
                        ],
                    )
                ]
            )
        )
        for sm in (80, 90, 100, 120):
            r = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        dest / "opendde-kernel",
                        "--target-sm",
                        str(sm),
                        "--",
                        "pred",
                        "-i",
                        job,
                        "--seeds",
                        "101,102",
                        "--plan",
                    ],
                    cwd=d,
                )
            )
            assert (
                r["n"] == n and r["portable_targets"] == [sm] and not r["gpu_executed"]
            )
            assert not r["compression"] and not r["early_stop"]
            assert r["native_if_eligible"] == (sm == 80 and legacy)
    print(arch, len(inventory), "installed files, 20 plans verified without a GPU")
