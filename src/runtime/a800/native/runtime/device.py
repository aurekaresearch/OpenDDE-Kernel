"""Inspect a visible logical GPU with the driver API. No primary context needed."""
from __future__ import annotations

import ctypes as ct
import uuid


def query(index):
    driver = ct.CDLL("libcuda.so.1")

    def call(fn, *args):
        error = fn(*args)
        if error:
            raise RuntimeError(f"{fn.__name__}: CUDA driver status {error}")

    device = ct.c_int()
    call(driver.cuInit,0)
    call(driver.cuDeviceGet,ct.byref(device),index)
    raw = (ct.c_ubyte * 16)()
    call(driver.cuDeviceGetUuid_v2,ct.byref(raw),device)
    capacity = ct.c_size_t()
    call(driver.cuDeviceTotalMem_v2,ct.byref(capacity),device)
    props = {}
    for k, number in (("major",75),("minor",76),("sm_count",16),("warp",10),("shared",97)):
        value = ct.c_int()
        call(driver.cuDeviceGetAttribute,ct.byref(value),number,device)
        props[k] = value.value
    props["capacity"] = capacity.value
    return "GPU-"+str(uuid.UUID(bytes=bytes(raw))), props


def supports(p):
    return (p["major"]==8 and p["minor"]==0 and p["sm_count"]==108 and
            p["warp"]==32 and p["shared"]>=163840 and p["capacity"] >= 76<<30)
