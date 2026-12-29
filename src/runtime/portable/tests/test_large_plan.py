"""Resolve requests in both the selector and worker on a host without CUDA."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "portable/native"
BUILD = runpy.run_path(str(NATIVE / "materialize.py"))


@pytest.mark.parametrize("sm", BUILD["SMS"])
def test_wide_layout_and_split_confidence(sm, tmp_path):
    compiler = os.environ.get("CXX", "c++")
    if not shutil.which(compiler):
        pytest.skip("C++20 compiler unavailable")
    out = tmp_path / "target"
    BUILD["materialize"](ROOT / "a800/native", NATIVE / "images", sm, out)
    core = out / "core"
    units = json.loads((core / "units.json").read_bytes())
    for family in ("frontend", "large"):
        assert [f for f in units[family] if f.endswith("geometry.hpp")] == [
            "adapter/shared/geometry.hpp"
        ]
    flags = ["-I" + str(folder) for folder in sorted({(core / f).parent for f in units["large"]})]
    source = Path(__file__).parent / "host/large_plan.cpp"
    exe = tmp_path / "plans"
    subprocess.run([compiler, "-std=c++20", "-O1", *flags, str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_large_allocator_scope(tmp_path):
    """Run the generated entry's environment policy in an isolated process."""
    compiler = os.environ.get("CXX", "c++")
    if not shutil.which(compiler):
        pytest.skip("C++20 compiler unavailable")
    out = tmp_path / "target"
    BUILD["materialize"](ROOT / "a800/native", NATIVE / "images", 80, out)
    code = (out / "core/adapter/frontend/entry.cpp").read_text()
    start = code.index("static void configure_large_blocks(")
    policy = code[start:code.index("int main(", start)]
    test = tmp_path / "allocator.cpp"
    test.write_text("""
#include <cstdlib>
#include <system_error>
#include <cassert>
#include <string_view>
""" + policy + """
int main(){
    const char* key="PYTORCH_ALLOC_CONF";
    unsetenv(key);
    unsetenv("PYTORCH_CUDA_ALLOC_CONF");
    unsetenv("ODE_CP_WORLD");
    configure_large_blocks(4096);
    assert(!getenv(key));
    for(const char* name:{"ODE_CP_WORLD","PYTORCH_CUDA_ALLOC_CONF"}){
        setenv(name,"existing",1);
        configure_large_blocks(4097);
        assert(!getenv(key));
        unsetenv(name);
    }
    configure_large_blocks(4097);
    assert(getenv(key) && std::string_view(getenv(key))=="max_split_size_mb:8192");
    setenv(key,"existing",1);
    configure_large_blocks(4097);
    assert(std::string_view(getenv(key))=="existing");
}
""")
    exe = tmp_path / "allocator"
    subprocess.run([compiler, "-std=c++20", str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
