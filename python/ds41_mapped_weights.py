"""Experimental HIP-visible file bytes; no full-model residency policy yet.

DLPack retains native storage after handle close. The prototype synchronizes the
GPU on final release before unregistering pages; do not use it as a fast eviction
backend without measuring/replacing that conservative synchronization.
"""

import ctypes as C
import operator
from pathlib import Path
import torch
from ds41_store import _Owned

_libraries = {}


class _Library:
    def __init__(self, path):
        self.api = C.CDLL(str(path))
        signatures = {
            "error": ([], C.c_char_p),
            "locked_bytes": ([], C.c_size_t),
            "open": ([C.c_char_p, C.c_uint64, C.c_size_t], C.c_void_p),
            "close": ([C.c_void_p], None),
            "dlpack": ([C.c_void_p, C.POINTER(C.c_int64), C.c_size_t], C.c_void_p),
            "dlpack_drop": ([C.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.api, "ds41_mapped_" + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)

    def checked(self, value):
        if not value:
            raise RuntimeError(
                self.error().decode() or "mapped weight operation failed"
            )
        return value


_capsule_new = C.pythonapi.PyCapsule_New
_capsule_new.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
_capsule_new.restype = C.py_object
_capsule_valid = C.pythonapi.PyCapsule_IsValid
_capsule_valid.argtypes = [C.py_object, C.c_char_p]
_capsule_valid.restype = C.c_int


class MappedFileBytes(_Owned):
    def __init__(self, path, offset, size, *, library=None):
        offset, size = operator.index(offset), operator.index(size)
        if not 0 <= offset <= 2**63 - 1 or not 1 <= size <= 8 << 30:
            raise ValueError("invalid mapped byte range")
        encoded = str(Path(path).resolve()).encode()
        if b"\x00" in encoded:
            raise ValueError("invalid path")
        binary = Path(
            library
            or Path(__file__).resolve().parents[1] / "build/libds41_mapped_weights.so"
        ).resolve()
        lib = _libraries.setdefault(binary, None)
        if lib is None:
            lib = _Library(binary)
            _libraries[binary] = lib
        self.bytes = size
        self.path = Path(path).resolve()
        self.offset = offset
        super().__init__(lib, lib.open(encoded, offset, size), lib.close)

    def tensor(self, shape=None):
        shape = tuple(
            operator.index(n) for n in ((self.bytes,) if shape is None else shape)
        )
        if not 1 <= len(shape) <= 8 or any(n < 1 for n in shape):
            raise ValueError("invalid mapped tensor shape")
        extent = 1
        for n in shape:
            extent *= n
        if extent != self.bytes:
            raise ValueError("mapped shape must cover byte payload")
        dimensions = (C.c_int64 * len(shape))(*shape)
        raw = None
        capsule = None
        lib = self._library
        try:
            raw = lib.checked(self._call(lib.dlpack, dimensions, len(shape)))
            capsule = _capsule_new(raw, b"dltensor", None)
            return torch.utils.dlpack.from_dlpack(capsule)
        finally:
            if raw and (capsule is None or _capsule_valid(capsule, b"dltensor")):
                lib.dlpack_drop(raw)


def locked_payload_stats():
    """Subset of host RAM, never an additional copy of pool resident bytes.

    Page alignment can charge overlapping file ranges twice: each mapping is
    independently locked. Includes DLPack owners surviving handle.close().
    """
    return {
        "mapped_locked_bytes": sum(
            lib.locked_bytes() for lib in _libraries.values() if lib is not None
        ),
        "accounting": "subset_of_resident_host_mapped_payload_not_additive",
    }
