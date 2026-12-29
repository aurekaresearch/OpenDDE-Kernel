"""Skip only the already-false deterministic toggle in a dedicated eager CP1 worker."""

import os
import sys
import threading
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace


def _unloaded():
    return "TORCHINDUCTOR_DETERMINISTIC" not in os.environ and all(
        name not in sys.modules
        for name in ("torch._inductor", "torch._inductor.config", "torch._dynamo")
    )


def _plain(fn, mod, name):
    return (
        type(fn) is FunctionType
        and fn.__globals__ is vars(mod)
        and fn.__code__.co_filename == mod.__file__
        and fn.__qualname__ == name
        and not fn.__closure__
        and not hasattr(fn, "__wrapped__")
    )


def _check(runner, seed, torch):
    try:
        root = Path(torch.__file__).parent
        return (
            _unloaded()
            and torch.__version__ == "2.12.1+cu130"
            and sys.version_info[:2] == (3, 13)
            and runner.seed_everything is seed.seed_everything
            and _plain(seed.seed_everything, seed, "seed_everything")
            and _plain(
                torch.use_deterministic_algorithms,
                torch,
                "use_deterministic_algorithms",
            )
            and seed.torch is torch
            and torch.__path__ == [str(root)]
            and all(
                sha256(path.read_bytes()).hexdigest() == digest
                for path, digest in (
                    (
                        Path(runner.__file__),
                        "5f61b47ac2da035607bcdc0aba415aab3d45e15a154b26edf9f7f6f17f017492",
                    ),
                    (
                        Path(seed.__file__),
                        "bf0f7e43977b281ce727ebd4967fc0c6782f3a0733fabe6b9811dd0d451d1703",
                    ),
                    (
                        root / "__init__.py",
                        "d9dfff4b75d46e4c75572200a3466b70231d05b0318e38ac1bd121789165fb49",
                    ),
                    (
                        root / "_inductor" / "config.py",
                        "1334d3ff79a793b93da405f9ea63a9eeaa14eeafdb8455bd2e3f63c1c4e5dc1c",
                    ),
                )
            )
        )
    except (AttributeError, OSError, TypeError):
        return False


@contextmanager
def worker_scope():
    import opendde.utils.seed as seed_module
    import runner.inference as runner
    import torch

    if not _check(runner, seed_module, torch):
        print("OPENDDE_P1_SEED_EAGER=decline source_or_import", flush=True)
        yield
        return

    original = runner.seed_everything
    implementation = original.__code__
    switch = torch.use_deterministic_algorithms
    body = switch.__code__
    owner = os.getpid(), threading.get_ident()
    live = True
    skipped = calls = 0

    def eligible():
        return (
            live
            and owner == (os.getpid(), threading.get_ident())
            and runner.seed_everything is wrapped
            and seed_module.seed_everything is original
            and seed_module.torch is torch
            and original.__code__ is implementation
            and torch.use_deterministic_algorithms is switch
            and switch.__code__ is body
            and _unloaded()
            and not torch.compiler.is_compiling()
            and torch._C._get_deterministic_algorithms() is False
            and torch._C._get_deterministic_algorithms_warn_only() is False
        )

    def toggle(mode):
        nonlocal skipped
        if mode is False and eligible():
            skipped += 1
            return None
        return torch.use_deterministic_algorithms(mode)

    def wrapped(seed, deterministic):
        nonlocal calls
        calls += 1
        if deterministic is not False or not eligible():
            return original(seed=seed, deterministic=deterministic)
        # Preserve stock seed bytecode, including Python, NumPy, CUDA and cudnn.
        # Never rebind a single attribute of the shared torch module.
        proxy = SimpleNamespace(
            random=torch.random,
            cuda=torch.cuda,
            backends=torch.backends,
            use_deterministic_algorithms=toggle,
        )
        fn = FunctionType(implementation, dict(original.__globals__, torch=proxy))
        return fn(seed=seed, deterministic=deterministic)

    runner.seed_everything = wrapped
    try:
        yield
    finally:
        live = False
        if runner.seed_everything is not wrapped:
            primary = sys.exc_info()[1]
            conflict = RuntimeError("P1 seed binding changed during prediction")
            if primary is None or (
                isinstance(primary, SystemExit) and not primary.code
            ):
                raise conflict
            primary.add_note(str(conflict))
        else:
            runner.seed_everything = original
            print(
                f"OPENDDE_P1_SEED_EAGER={skipped}/{calls} "
                f"inductor={'torch._inductor' in sys.modules} dynamo={'torch._dynamo' in sys.modules} "
                f"config={'torch._inductor.config' in sys.modules} restored=True",
                flush=True,
            )
