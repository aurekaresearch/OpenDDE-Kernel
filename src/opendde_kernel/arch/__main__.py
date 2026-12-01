"""``python -m opendde_kernel.arch [--json] [--device N]``: the device profile and every kernel family's member on it."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--warm", action="store_true", help="also build / compile every family's member for this device")
    parser.add_argument("--tune", action="store_true",
                        help="sweep the tunable members' tile candidates on this device and persist the winners (LIFERNEL_TUNE=sweep), then warm")
    args = parser.parse_args(argv)
    import os

    from opendde_kernel import arch

    device = None if args.device is None else f"cuda:{args.device}"
    if args.tune:
        os.environ["LIFERNEL_TUNE"] = "sweep"
        arch.reset_all()
    if args.warm or args.tune:
        arch.load_builtin_families()
        for fam in arch.families():
            try:
                fam.warm(device)
            except Exception as error:  # noqa: BLE001
                print(f"{fam.name}: warm failed: {type(error).__name__}: {error}", file=sys.stderr)
    if args.json:
        print(json.dumps(arch.report(device), indent=1, default=str))
    else:
        print("\n".join(arch.report_lines(device)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
