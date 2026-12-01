"""Select the wheel tag for native and backend-selector release profiles."""

import os
from pathlib import Path

from setuptools import Distribution, setup


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        # Source-only wheels carry Python plus JIT build inputs, not a native
        # ABI. Only wheels that actually contain native payload get ABI tags.
        package = Path(__file__).resolve().parent / "src/opendde_kernel"
        native = any(package.rglob("*.so")) or any(package.rglob("*.pyd"))
        if native and os.environ.get("LIFERNEL_PURE_PYTHON", "0") == "1":
            raise RuntimeError("Cannot label a wheel containing native libraries as pure Python")
        return native


setup(distclass=BinaryDistribution)
