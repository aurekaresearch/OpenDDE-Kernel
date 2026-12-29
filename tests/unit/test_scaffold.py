"""CPU-only checks for scaffolding; these do not validate model correctness."""

import os
import runpy
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ScaffoldTests(unittest.TestCase):
    def test_import_without_site_packages_or_gpu_dependencies(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        version = runpy.run_path(str(ROOT / "src/opendde_kernel/_version.py"))["__version__"]
        code = """
import sys
import opendde_kernel
import opendde_kernel.ops
import opendde_kernel.reference
import opendde_kernel.distributed
import opendde_kernel.runtime.torch_distributed
import opendde_kernel.ops.pair_gate
# This source candidate does not claim a CUDA/Torch binary ABI in its version.
assert opendde_kernel.__version__ == sys.argv[1]
assert 'ParallelConfig' in opendde_kernel.__all__
assert not any(name.split('.')[0] in {'torch', 'opendde', 'triton', 'numpy'}
               for name in sys.modules)
"""
        subprocess.run([sys.executable, "-S", "-c", code, version], env=env, check=True)



if __name__ == "__main__":
    unittest.main()
