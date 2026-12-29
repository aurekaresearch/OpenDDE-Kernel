"""Linux wheel console entry. Keep ordinary OpenDDE and training CLI semantics."""


def main():
    import sys

    argv = sys.argv[1:]
    standalone_help = argv in (["-h"], ["--help"])
    model_command = "--" in argv and argv[argv.index("--") + 1:][:1] == ["pred"]
    series_help = "--series" in argv and "--" not in argv and any(
        a in ("-h", "--help") for a in argv
    ) and argv[0].startswith("-")
    if not (standalone_help or model_command or series_help):
        from opendde_kernel.integrations.opendde import main as legacy
        return legacy()

    from pathlib import Path
    base = Path(__file__).resolve().parent
    if "torch" in sys.modules or any(
        name.split(".", 1)[0] in {"a800", "runtime", "ode_portable"} for name in sys.modules
    ):
        import os
        os.execv(sys.executable, [sys.executable, "-B", str(base / "opendde-kernel"), *argv])
        raise RuntimeError("execv returned")

    old_path = sys.path[:]
    old_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(base), str(base / "portable")]
        from ode_portable.entry import main as predict
        return predict(base, argv)
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
