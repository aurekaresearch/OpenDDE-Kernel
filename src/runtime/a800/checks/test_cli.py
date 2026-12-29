"""CPU-only interface, schedule, malformed option and bad completion tests."""

import copy, contextlib, io, os, subprocess, sys, tempfile
from pathlib import Path
from unittest.mock import patch

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve() / "native"
sys.path.insert(0, str(root))
from runtime.cli import command375, schedule375

with tempfile.TemporaryDirectory() as td:
    prog = Path(td) / "schedule"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            here / "protocol_test.cpp",
            "-o",
            prog,
        ],
        check=True,
    )
    for i in range(4):
        env = dict(os.environ)
        env.pop("ODE_OPTIONS375", None)
        if i:
            env["ODE_OPTIONS375"] = str(i)
        subprocess.run([prog, str(i)], env=env, check=True)

with patch.dict(os.environ, {"OPENDDE_ROOT_DIR": "/data"}):
    for m in range(4):
        flags = ["--attn-compression"] if m & 1 else []
        if m & 2:
            flags += ["--early-stop"]
        args = command375(
            [
                "--devices",
                "0",
                *flags,
                "--",
                "pred",
                "-i",
                "job.json",
                "-o",
                "out",
                "-n",
                "opendde_v2",
                "--dtype",
                "bf16",
                "--step",
                "25",
                "--cycle",
                "10",
                "--sample",
                "5",
                "--seeds",
                "101,102",
                "--use_msa",
                "true",
                "--use_template",
                "false",
                "--use_rna_msa",
                "false",
            ]
        )
        assert args == [
            "--device",
            "0",
            "--input",
            "job.json",
            "--checkpoint",
            "/data/checkpoint/opendde_v2.pt",
            "--output",
            "out",
            "--seeds",
            "101,102",
            *flags,
        ]
    for args in (
        ["--devices", "0,1", "--", "pred", "-i", "x", "-o", "out"],
        ["--early", "--", "pred", "-i", "x", "-o", "out"],
        ["--", "pred", "-i", "x", "-o", "out", "--cycle", "3"],
        ["--", "train"],
        ["--", "pred", "-i", "x", "-o", "out", "--early-stop"],
    ):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                command375(args)
            except SystemExit as exc:
                assert exc.code != 0
            else:
                raise AssertionError(args)

rows = {
    "OPTIONS375": [["3", "5", "10", "18724", "1001", "192"]],
    "DRIFT375": [
        [
            str(i),
            str(k),
            "0",
            "0.1" if i == 2 and k >= 3 else "0",
            str(5 if i == 1 and k >= 4 else 10),
        ]
        for i, stop in ((1, 5), (2, 10))
        for k in range(1, stop + 1)
    ],
    "FEED287": [["215", "720", "705"]],
    "JOINT117": [
        [
            "five",
            *map(
                str,
                [
                    215,
                    720,
                    720,
                    720,
                    720,
                    720,
                    720,
                    240,
                    3600,
                    3600,
                    48 * 12288 * 516 + 256,
                    ((215 * 215 * 516 + 255) // 256) * 256,
                    2,
                ],
            ),
        ]
    ],
    "PRECISION207": [["5", "10", "0", "0", "0"]],
}


def run(v, m):
    return schedule375(lambda k: v.get(k, []), 215, m)


assert run(rows, 3) == [5, 10] and run({}, 0) == [10, 10]
for key, row, slot, bad in [
    ("OPTIONS375", 0, 0, "1"),
    ("OPTIONS375", 0, 3, "0"),
    ("DRIFT375", 3, 2, "nan"),
    ("DRIFT375", 3, 3, ".021"),
    ("JOINT117", 0, 3, "960"),
    ("FEED287", 0, 2, "704"),
]:
    edited = copy.deepcopy(rows)
    edited[key][row][slot] = bad
    try:
        run(edited, 3)
    except ValueError:
        pass
    else:
        raise AssertionError(key)
print("CLI, option reporting, invalid inputs OK")

# Same stopping protocol with a compact BF16 graph. Cover unequal seed depths.
for n in (5, 63, 64, 99, 100, 101, 127, 128):
    compact = copy.deepcopy(rows)
    compact.pop("PRECISION207")
    compact["JOINT117"] = [["off", str(n), "720", *(["0"] * 11)]]
    compact["FEED287"] = [[str(n), "0", "0"]]
    assert schedule375(lambda k: compact.get(k, []), n, 3) == [5, 10]
    for key, slot, bad in [("JOINT117", 2, "960"), ("FEED287", 1, "720"),
                           ("OPTIONS375", 3, "0"), ("OPTIONS375", 5, "191")]:
        edited = copy.deepcopy(compact)
        edited[key][0][slot] = bad
        try:
            schedule375(lambda k: edited.get(k, []), n, 3)
        except ValueError:
            continue
        raise AssertionError((n, key, slot))
