"""Build OpenDDE Kernel from the editable source tree, without a device or model data."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent
CORE = BASE/"core"
ENTRY = ("opendde-kernel","predict.py","install.py","runtime/__init__.py","runtime/request.py","runtime/device.py","runtime/cli.py","runtime/bootstrap.py","runtime/adapter_fallback.py","fallback/opendde_kernel-1.1.0rc2-1sba1b9f28f6-py3-none-manylinux_2_34_x86_64.whl")
MAIN = "prefix91 input b47 b48 b49 b50b ta_launch ta_driver arena pair_launch pair_session pair_program"
SOURCES = {"frontend":"entry", "small":MAIN+" b83b_driver", "medium":MAIN, "large":MAIN}
LIBS = ("libtorch_cpu.so","libtorch_cuda.so","libc10.so","libc10_cuda.so")
CUDA = ("libcublas.so.13","libcudart.so.13")
EVP = b"""#include <cstddef>
extern "C" {
struct evp_md_st;
struct engine_st;
const evp_md_st *EVP_sha256(void);
int EVP_Digest(const void*, std::size_t, unsigned char*, unsigned int*, const evp_md_st*, engine_st*);
}
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")


def verify_attention(base):
    package=base/"kernels/attention"
    identity=json.loads((package/"identity.json").read_bytes())
    for name in ("core","pack"):
        if digest((package/(name+".cu")).read_bytes())!=identity["kernels"][name]["source"]:
            raise ValueError("attention source changed, regenerate and review its device image")
    header=base/"core/operators/large-medium/range_images.inc"
    if digest(header.read_bytes())!=identity["header_sha256"]:
        raise ValueError("attention header does not match the reviewed build")


def units():
    sources=json.loads((CORE/"units.json").read_bytes())
    if sources.keys()!=SOURCES.keys():
        raise ValueError("worker families")
    observed=set()
    for k,paths in sources.items():
        if len(set(Path(p).name for p in paths))!=len(paths):
            raise ValueError("ambiguous source in "+k)
        for p in paths:
            path=CORE/p
            if not path.is_relative_to(CORE) or path.resolve()!=path or not path.is_file():
                raise ValueError(p)
            observed.add(path)
    disk={p for p in CORE.rglob("*") if p.is_file() and p.name not in ("units.json","assets.json")}
    if disk!=observed:
        raise ValueError(f"source inventory differs: {disk ^ observed}")
    return sources


def compile_args(family):
    if family=="frontend":
        return [["g++","-std=c++20","-O2","-ffp-contract=off","-DODE72_CRYPTO3_ABI",
                 "entry.cpp","-l:libcrypto.so.3","-o","entry"]]
    names=SOURCES[family].split()
    common=("g++ -std=c++20 -DB47_LIBRARY -DB49_NO_ARCHIVE -DODE72_CRYPTO3_ABI -DODE91_CUDA "
            "-O1 -Wall -Wextra -Werror -I. -isystem include -isystem cu13 "
            "-isystem cuda-headers -isystem cuda-headers/cccl").split()
    if family=="small":common+=["-DCOMPACT22"]
    # High workspace traffic in the large worker. Elide materialization of
    # the second per-row affine when its consumer is a 16-head projection.
    if family=="large":common+=["-DSTREAM_PAIR_BIAS"]
    commands=[]
    for name in names:
        flags=["-ffp-contract=off"] if name in ("input","prefix91") else []
        commands.append(common+["-c",name+".cpp","-o",name+".o"]+flags)
    commands.append(["g++",*[s+".o" for s in names],"lib/libnpyrandom.a","-Llib",
                     "-Wl,--allow-shlib-undefined","-ltorch_cpu","-lc10","-Wl,--no-as-needed",
                     "-ltorch_cuda","-lc10_cuda","-l:libcublas.so.13","-l:libcudart.so.13",
                     "-l:libcuda.so.1","-l:libcrypto.so.3","-ldl","-o","prefix"])
    return commands


def installed_sdk(root):
    torch=importlib.metadata.distribution("torch")
    if torch.version.split("+")[0]!="2.12.1":
        raise ValueError("use PyTorch 2.12.1 with CUDA 13.0")
    t=Path(torch.locate_file("torch")).resolve()
    cuda=t.parent/"nvidia/cu13"
    np=Path(importlib.metadata.distribution("numpy").locate_file("numpy")).resolve()
    if not (np/"_core/include/numpy").is_dir() or not (np/"random/lib/libnpyrandom.a").is_file():
        raise ValueError("NumPy must provide _core headers and random/lib/libnpyrandom.a")
    root.mkdir()
    (root/"include").mkdir()
    for child in (t/"include").iterdir():
        (root/"include"/child.name).symlink_to(child)
    (root/"include/numpy").symlink_to(np/"_core/include/numpy")
    (root/"cu13").symlink_to(cuda/"include")
    (root/"lib").mkdir()
    for name,path in [(x,t/"lib"/x) for x in LIBS]+[(x,cuda/"lib"/x) for x in CUDA]+[
        ("libnpyrandom.a",np/"random/lib/libnpyrandom.a"),
        ("libcuda.so.1",Path(os.environ.get("OPENDDE_CUDA_DRIVER","/usr/lib/x86_64-linux-gnu/libcuda.so.1")))]:
        (root/"lib"/name).symlink_to(path.resolve(strict=True))
    return root


def compile_one(name,paths,out,sdk,headers):
    cwd=out/name
    cwd.mkdir()
    for folder in ("lib","include","cu13"):
        (cwd/folder).symlink_to(sdk/folder)
    (cwd/"cuda-headers").symlink_to(headers)
    (cwd/"openssl").mkdir()
    (cwd/"openssl/evp.h").write_bytes(EVP)
    source={}
    for rel in paths:
        data=(CORE/rel).read_bytes()
        source[rel]=digest(data)
        (cwd/Path(rel).name).write_bytes(data)
    commands=compile_args(name)
    env=dict(os.environ,TMPDIR=str(cwd))
    for var in ("CPATH","CPLUS_INCLUDE_PATH","C_INCLUDE_PATH","LIBRARY_PATH"):
        env.pop(var,None)
    with (cwd/"compiler.log").open("xb") as log:
        for cmd in commands:
            print(name,cmd[cmd.index("-o")+1],flush=True)
            subprocess.run(cmd,cwd=cwd,check=True,timeout=420,env=env,stdout=log,stderr=subprocess.STDOUT)
    exe=cwd/("entry" if name=="frontend" else "prefix")
    save(cwd/"receipt.json",dict(commands=commands,source=source,binary=digest(exe.read_bytes())))
    return exe


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=2,choices=range(1,5))
    parser.add_argument("--sdk",type=Path,help="optional extracted SDK with include, cu13 and lib")
    parser.add_argument("--headers",type=Path,help="CUDA 13 include root with crt and cccl")
    a=parser.parse_args()
    if sys.platform!="linux" or platform.machine()!="x86_64":
        raise SystemExit("This native worker needs Linux x86_64")
    os.umask(0o077)
    out=a.out.resolve()
    out.mkdir()
    sdk=a.sdk.resolve(strict=True) if a.sdk else installed_sdk(out/"sdk")
    if a.sdk:
        subprocess.run(["sha256sum","--strict","--quiet","-c","SDK.sha256"],cwd=sdk,check=True)
    headers=(a.headers or sdk/"cu13").resolve(strict=True)
    for name in ("crt/host_config.h","crt/host_defines.h","cccl/nv/target"):
        if not (headers/name).is_file():
            raise ValueError(f"missing CUDA 13 header {name}; see headers.lock")
    verify_attention(BASE)
    assets=json.loads((CORE/"assets.json").read_bytes())
    stage=out/"runtime.tmp"
    stage.mkdir()
    (stage/"assets").mkdir()
    for name,sha in assets.items():
        if name!=Path(name).name:
            raise ValueError("unexpected asset path")
        data=(BASE/"assets"/name).read_bytes()
        if digest(data)!=sha:
            raise ValueError("asset differs: "+name)
        (stage/"assets"/name).write_bytes(data)
    binaries={}
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        jobs={k:pool.submit(compile_one,k,v,out,sdk,headers) for k,v in units().items()}
        for k,task in jobs.items():
            key="entry" if k=="frontend" else "worker-"+k
            shutil.copy2(task.result(),stage/key)
            binaries[key]=digest((stage/key).read_bytes())
    (stage/"runtime").mkdir()
    (stage/"fallback").mkdir()
    for rel in ENTRY:
        shutil.copy2(BASE/("predict.py" if rel=="opendde-kernel" else rel),stage/rel)
        if rel=="opendde-kernel":(stage/rel).chmod(0o755)
    compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0]
    save(stage/"manifest.json",dict(schema=1,compiler=compiler,assets=assets,binaries=binaries,
         launcher={rel:digest((stage/rel).read_bytes()) for rel in ENTRY}))
    stage.rename(out/"runtime")
    print("Built",out/"runtime")


if __name__=="__main__":
    main()
