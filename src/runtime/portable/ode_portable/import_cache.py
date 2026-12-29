"""Overlap bytecode generation with imports in a cold, isolated CLI worker."""

import _imp
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Only libraries on the feature-building import path. Exclude large training,
# compiler and test trees. Importlib still validates every source before use.
_GROUPS = (
    ("torch", "torch/nn", "torch/utils", "torch/optim", "torch/fx", "torch/ao"),
    ("typing_extensions", "pynvml", "torch/cuda", "torch/amp", "torch/_library",
     "torch/_prims", "torch/_decomp", "torch/_functorch", "torch/distributions"),
    ("torch/_vendor", "torch/_higher_order_ops", "torch/export", "torch/_export",
     "torch/distributed", "torchgen", "triton"),
    ("numpy", "torch/autograd", "torch/_refs", "torch/_subclasses", "torch/jit", "yaml", "dill"),
    ("scipy", "joblib", "dateutil"),
    ("pandas", "narwhals", "urllib3", "requests", "absl"),
    ("optree", "networkx", "sklearn"),
    ("pydantic", "Bio", "biotite", "opendde", "runner"),
)


def _build(prefix, folders):
    import py_compile

    sys.pycache_prefix = prefix

    def compile_file(path):
        try:
            py_compile.compile(
                path, doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
            )
        except (OSError, py_compile.PyCompileError):
            # Importlib falls back to normal source loading.
            pass

    for directory in map(Path, folders):
        if directory.is_file():
            compile_file(str(directory))
            continue
        for top, dirs, files in os.walk(directory):
            dirs[:] = [] if directory.name == "torch" else [
                d for d in dirs if d not in ("tests", "test", "__pycache__")
            ]
            for name in files:
                if name.endswith(".py"):
                    compile_file(os.path.join(top, name))


def _cold_groups():
    if (sys.implementation.name != "cpython" or sys.platform != "linux"
            or sys.pycache_prefix is not None or sys.flags.optimize
            or sys.warnoptions or sys._xoptions or _imp.check_hash_based_pycs == "never"):
        return []
    try:
        if len(os.sched_getaffinity(0)) < len(_GROUPS) + 1:
            return []
        groups = []
        for names in _GROUPS:
            paths = []
            for name in names:
                package, _, child = name.partition("/")
                spec = importlib.util.find_spec(package)
                if spec and spec.origin and spec.origin.endswith("/__init__.py"):
                    if package == "torch" and spec.cached and Path(spec.cached).is_file():
                        return []
                    paths.append(str(Path(spec.origin).parent / child))
                elif not child and spec and spec.origin and spec.origin.endswith(".py"):
                    paths.append(spec.origin)
            if paths:
                groups.append(paths)
        return groups
    except (OSError, ImportError, ValueError):
        return []


@contextmanager
def cold_imports():
    """Only the child uses the private cache. Never change the installation."""
    groups = _cold_groups()
    if not groups:
        yield
        return
    workers = []
    try:
        temp = tempfile.TemporaryDirectory(prefix="imports-", dir=os.getcwd())
    except OSError:
        yield
        return
    with temp as prefix:
        try:
            for folders in groups:
                try:
                    workers.append(subprocess.Popen(
                        [sys.executable, "-IBS", __file__, prefix, *folders],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    ))
                except OSError:
                    break
            if workers:
                sys.pycache_prefix = prefix
            yield
        finally:
            if sys.pycache_prefix == prefix:
                sys.pycache_prefix = None
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.wait()


if __name__ == "__main__":
    _build(sys.argv[1], sys.argv[2:])
