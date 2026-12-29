"""Compile the SM80 full-width attention kernels using CUDA 13 NVRTC, without a GPU."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parent
HEADER=ROOT.parents[1]/"core/operators/large-medium/range_images.inc"
OPTIONS=(b"--gpu-architecture=sm_80",b"--std=c++17",b"--ptxas-options=-v")


def require(code):
    if code:
        raise RuntimeError(f"NVRTC returned {code}")


def build(src,filename=b"probe.cu"):
    lib=ct.CDLL(os.getenv("OPENDDE_NVRTC","libnvrtc.so.13"))
    program=ct.c_void_p()
    require(lib.nvrtcCreateProgram(ct.byref(program),src,filename,0,None,None))
    try:
        rc=lib.nvrtcCompileProgram(program,len(OPTIONS),(ct.c_char_p*len(OPTIONS))(*OPTIONS))
        size=ct.c_size_t()
        require(lib.nvrtcGetProgramLogSize(program,ct.byref(size)))
        log=ct.create_string_buffer(size.value)
        require(lib.nvrtcGetProgramLog(program,log))
        if rc:
            raise RuntimeError(log.value.decode())
        require(lib.nvrtcGetCUBINSize(program,ct.byref(size)))
        dst=ct.create_string_buffer(size.value)
        require(lib.nvrtcGetCUBIN(program,dst))
        data=dst.raw
        if data[:4]!=b"\x7fELF" or struct.unpack_from("<H",data,18)[0]!=190:
            raise ValueError("expected CUDA ELF")
        return data
    finally:
        require(lib.nvrtcDestroyProgram(ct.byref(program)))


def generate():
    report={}
    text=[]
    for name in ("pack","core"):
        src=(ROOT/(name+".cu")).read_bytes()
        binary=build(src)
        sha=hashlib.sha256(binary).hexdigest()
        report[name]=dict(source=hashlib.sha256(src).hexdigest(),cubin=sha,bytes=len(binary))
        text.append(f'inline static constexpr char {name}sha23[]="{sha}";')
        text.append(f'alignas(16) inline static constexpr unsigned char {name}23[]={{')
        for start in range(0,len(binary),24):
            text.append(",".join(map(str,binary[start:start+24]))+",")
        text.append("};")
    # Partial first KV page. The same masking is needed for retries.
    src=(ROOT/'core.cu').read_bytes()
    initial=b'blockcopy(ad+dest*4,start);'
    if src.count(initial)!=2:raise ValueError('unrecognized initial load')
    src=src.replace(initial,b'tailcopy(ad+dest*4,x,n,0,tid);')
    binary=build(src,b'short.cu')
    digest=hashlib.sha256(binary).hexdigest()
    report['short']=dict(source=hashlib.sha256(src).hexdigest(),cubin=digest,bytes=len(binary))
    text+=['','#ifdef COMPACT22','inline static constexpr char shortsha195[]="'+digest+'";',
           'alignas(16) inline static constexpr unsigned char short195[]={']
    for start in range(0,len(binary),32):
        text.append(",".join(map(str,binary[start:start+32]))+",")
    text+=['};','#endif']
    return ("\n".join(text)+"\n").encode(),report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="write a new header for explicit review, instead of checking the current one")
    args=p.parse_args()
    payload,report=generate()
    matches=HEADER.read_bytes()==payload
    identity=dict(kernels=report,header_sha256=hashlib.sha256(payload).hexdigest(),
                  options=[x.decode() for x in OPTIONS],gpu_executed=False)
    locked=json.loads((ROOT/"identity.json").read_bytes())
    locked.pop("matches",None)
    print(json.dumps(dict(identity,matches=matches),indent=2))
    if args.out:
        with args.out.open("xb") as f:f.write(payload)
    elif not matches or identity!=locked:
        raise SystemExit("header differs from rebuilt kernels")
