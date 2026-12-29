"""Compile the existing 16-head BF16 attention on the active CUDA architecture."""

import ctypes as c
import hashlib
import math
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2] / "a800/native/kernels/attention"
SOURCES = {
    "pack": "8861d04491b26f2fe0ba872479d5ed5cb3c0e80fa642bd33c247382f0831c68f",
    "core": "468bd5f4e17660808c37c5b02e36299232f2c1990f53c3b3733ca3f62ad65434",
}


def source():
    files = {}
    for name, pin in SOURCES.items():
        data = (ROOT / (name + ".cu")).read_bytes()
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("attention source mismatch")
        files[name] = data.decode()
    # A slab can have one outer row. Mask the first page for short keys
    # in both the fast and the stable path, exactly as in the native builder.
    body = files["core"]
    before = "blockcopy(ad+dest*4,start);"
    if body.count(before) != 2:
        raise ValueError("unexpected attention ABI")
    body = body.replace(before, "tailcopy(ad+dest*4,x,n,0,tid);")
    return (files["pack"] + "\n" + body).encode()


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA attention API error {rc}")


def compile_image(sm):
    if sm not in (80, 90, 100, 120):
        raise ValueError("unsupported architecture")
    try:
        lib = c.CDLL("libnvrtc.so.13")
    except OSError:
        files = [
            Path(p) / "nvidia/cu13/lib/libnvrtc.so.13"
            for p in sys.path
            if Path(p).is_absolute()
        ]
        lib = c.CDLL(str(next(f for f in files if f.is_file())))
    prog = c.c_void_p()
    check(lib.nvrtcCreateProgram(c.byref(prog), source(), b"pair.cu", 0, None, None))
    try:
        opts = (c.c_char_p * 2)(f"--gpu-architecture=sm_{sm}".encode(), b"--std=c++17")
        rc = lib.nvrtcCompileProgram(prog, len(opts), opts)
        size = c.c_size_t()
        if rc:
            check(lib.nvrtcGetProgramLogSize(prog, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetCUBINSize(prog, c.byref(size)))
        dst = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, dst))
        image = dst.raw
        flags = struct.unpack_from("<I", image, 48)[0]
        arch = flags & 255 if flags & 255 not in (2, 4) else (flags >> 8) & 255
        if (
            image[:4] != b"\x7fELF"
            or int.from_bytes(image[18:20], "little") != 190
            or arch != sm
        ):
            raise ValueError("invalid attention CUDA object")
        return image
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(prog)))


class Attention:
    """Process-local module owned by one inference runner on its current stream."""

    def __init__(self):
        self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = torch.cuda.get_device_capability(self.device)
        self.sm = major * 10 + minor
        image = compile_image(self.sm)
        self.sha = hashlib.sha256(image).hexdigest()
        self.driver = c.CDLL("libcuda.so.1")
        self.module = c.c_void_p()
        check(self.driver.cuModuleLoadData(c.byref(self.module), image))
        self.pack = self.func(b"natural_bias")
        self.core = self.func(b"natural_k")
        self.calls = 0

    def func(self, name):
        fn = c.c_void_p()
        check(self.driver.cuModuleGetFunction(c.byref(fn), self.module, name))
        return fn

    def launch(self, fn, grid, *args):
        params = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
        stream = c.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(fn, *grid, 128, 1, 1, 0, stream, params, None))

    def pointer(self, x):
        if (
            x.device != self.device
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError("expected aligned contiguous BF16 on the current GPU")
        return c.c_void_p(x.data_ptr())

    def bias(self, b):
        h, n, m = b.shape
        nt = (n + 63) // 64
        if h != 16 or n != m or n <= 0 or 16 * (nt * 64) ** 2 >= 2**32:
            raise ValueError("unexpected attention bias")
        out = b.new_empty((16, nt, nt, 4096))
        self.launch(
            self.pack,
            (nt, nt, 16),
            self.pointer(b),
            self.pointer(out),
            c.c_int(n),
            c.c_int(nt),
        )
        return out

    def run(self, kvqg, tiles):
        rows, n, width = kvqg.shape
        nt = (n + 63) // 64
        if (
            width != 2048
            or not 0 < rows <= 16383
            or not 0 < n <= 16383
            or tiles.shape != (16, nt, nt, 4096)
        ):
            raise ValueError("invalid KVQG geometry or active lanes")
        out = kvqg.new_empty((rows, n, 512))
        self.launch(
            self.core,
            (nt, 4 * rows, 4),
            self.pointer(kvqg),
            self.pointer(tiles),
            self.pointer(out),
            c.c_int(n),
            c.c_int(nt),
            c.c_double(math.log2(math.e) / math.sqrt(32)),
        )
        self.calls += 1
        return out
