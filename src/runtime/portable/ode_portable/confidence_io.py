"""Stream the stock, two-decimal confidence arrays without per-cell Python calls."""

from functools import lru_cache
import json
from types import FunctionType, MethodType

import numpy as np


@lru_cache(maxsize=1)
def _table():
    # The stock writer calls ndarray.tolist() after rounding in float32.
    # Keep the exact binary32-to-Python-float representation, including tails.
    values = np.arange(6401, dtype=np.float32) / np.float32(100)
    tokens = [repr(float(v)).encode("ascii") for v in values]
    regular = np.asarray([b", " + t for t in tokens], dtype="S26")
    first = np.asarray([b"], [" + t for t in tokens], dtype="S26")
    return values.view(np.uint32), regular, first


def _write_matrix(output, matrix):
    width = matrix.shape[1]
    rows = max(1, 65536 // width)
    bits, regular, first = _table()
    output.write(b"[")
    for start in range(0, len(matrix), rows):
        block = matrix[start:start + rows]
        if start:
            output.write(b", ")
        # Validate every cell, including the sign of zero. An unfamiliar
        # representation takes the general encoder without changing the value.
        if block.min() >= 0 and block.max() <= 64:
            codes = np.rint(block * 100).astype(np.int32)
            if np.array_equal(bits[codes], block.view(np.uint32)):
                text = regular[codes]
                text[:, 0] = first[codes[:, 0]]
                payload = text.tobytes().translate(None, b"\0")
                # The first row of this block starts with "[" instead of "], [".
                output.write(memoryview(payload)[3:])
                output.write(b"]")
                continue
        encoded = json.dumps(block.tolist()).encode("ascii")
        output.write(encoded[1:-1])
    output.write(b"]")


def _write_full(data, path):
    with open(path, "wb") as output:
        output.write(b"{")
        for i, (key, value) in enumerate(data.items()):
            if i:
                output.write(b", ")
            output.write(json.dumps(key).encode("ascii") + b": ")
            if (value.dtype == np.float32 and value.ndim == 2
                    and value.size >= 4096):
                _write_matrix(output, value)
            else:
                output.write(json.dumps(value.tolist()).encode("ascii"))
        output.write(b"}")


def bind(dumper):
    """Use a private writer on this instance. Stock owns staging, ranking and publication."""
    from opendde.utils import file_io
    from runner import dumper as stock
    from .startup import pinned

    method = stock.DataDumper._save_confidence
    save = stock.save_json
    if (not isinstance(method, FunctionType) or method.__globals__ is not vars(stock)
            or method.__closure__ or save is not file_io.save_json
            or not pinned(stock, "75495b9cc293ae1285c1ab97fe09bbcef4a8e33e80357fa7546bc3e671685120")
            or not pinned(file_io, "03a5f0828316e39004ca4710caa0687e93260b0c1bf5e83ddada4100ea4dc40c")):
        return

    def encode(data, output_fpath, indent=4):
        if (indent is None and isinstance(data, dict)
                and all(type(k) is str and type(v) is np.ndarray for k, v in data.items())):
            return _write_full(data, output_fpath)
        return save(data, output_fpath, indent=indent)

    local = FunctionType(method.__code__, dict(vars(stock), save_json=encode),
                         method.__name__, method.__defaults__)
    local.__kwdefaults__ = method.__kwdefaults__
    dumper._save_confidence = MethodType(local, dumper)
