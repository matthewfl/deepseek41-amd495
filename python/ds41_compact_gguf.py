"""Read compact GGUF metadata/tensor headers only; never mmap Engram/weights."""

import hashlib
import json
import math
import os
from pathlib import Path
import struct

MODEL = Path(
    "/home/llm-server/llm-lab/models/Lucebox-DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf"
)
SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


class CompactHeader:
    def __init__(self, path=MODEL):
        self.path = Path(path)
        self.f = self.path.open("rb")
        self.fingerprint = self._stat(os.fstat(self.f.fileno()))
        self.size = self.fingerprint[2]
        self.blobs = {}
        self.metadata = {}
        self.tensors = {}
        try:
            if self.f.read(4) != b"GGUF" or self.number("I") != 3:
                raise ValueError("GGUFv3 required")
            tensors, keys = self.number("Q"), self.number("Q")
            if tensors > 1000000 or keys > 100000:
                raise ValueError("unbounded header counts")
            for _ in range(keys):
                name = self.string()
                dtype = self.number("I")
                keep = name.endswith(".sidecar") or name in (
                    "general.alignment",
                    "general.architecture",
                )
                value = self.value(dtype, keep)
                if keep:
                    self.metadata[name] = value
            for _ in range(tensors):
                name = self.string()
                rank = self.number("I")
                if not 1 <= rank <= 4:
                    raise ValueError("invalid tensor rank")
                shape = [self.number("Q") for _ in range(rank)]
                if any(n < 1 for n in shape):
                    raise ValueError("invalid tensor extent")
                dtype, offset = self.number("I"), self.number("Q")
                self.tensors[name] = dict(shape=shape, type=dtype, offset=offset)
            alignment = self.metadata.get("general.alignment", 32)
            if (
                not isinstance(alignment, int)
                or alignment < 1
                or alignment > 1048576
                or alignment & (alignment - 1)
            ):
                raise ValueError(f"invalid alignment: {alignment}")
            self.data_start = (self.f.tell() + alignment - 1) // alignment * alignment
            if self.data_start > self.size:
                raise ValueError("header exceeds file")
        except BaseException:
            self.f.close()
            raise

    def number(self, code):
        size = struct.calcsize("<" + code)
        value = self.f.read(size)
        if len(value) != size:
            raise ValueError("truncated GGUF")
        return struct.unpack("<" + code, value)[0]

    def skip(self, size):
        if size < 0 or self.f.tell() + size > self.size:
            raise ValueError("out of bounds header")
        self.f.seek(size, 1)

    def string(self):
        size = self.number("Q")
        if size > 64 << 20:
            raise ValueError("unbounded GGUF string")
        value = self.f.read(size)
        if len(value) != size:
            raise ValueError("truncated string")
        return value.decode("utf-8")

    def value(self, dtype, keep=False, depth=0):
        if depth > 2:
            raise ValueError("excessive array nesting")
        if dtype in SCALARS:
            value = self.number(SCALARS[dtype])
            return value if keep else None
        if dtype == 8:
            if keep:
                return self.string()
            self.skip(self.number("Q"))
            return None
        if dtype == 9:
            item, count = self.number("I"), self.number("Q")
            if count > 100000000:
                raise ValueError("unbounded array")
            if keep and item == 0:
                if count > 16 << 20:
                    raise ValueError("unbounded decode table")
                data = self.f.read(count)
                if len(data) != count:
                    raise ValueError("truncated decode table")
                key = hashlib.sha256(data).hexdigest()
                self.blobs[key] = data
                return dict(bytes=count, sha256=key)
            if not keep and item in SCALARS:
                self.skip(count * struct.calcsize("<" + SCALARS[item]))
                return None
            if keep and count > 100000:
                raise ValueError("unbounded retained array")
            result = []
            for _ in range(count):
                value = self.value(item, keep, depth + 1)
                if keep:
                    result.append(value)
            return result if keep else None
        raise ValueError("unknown GGUF metadata type")

    @staticmethod
    def _stat(stat):
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def assert_unchanged(self):
        if (
            self._stat(os.fstat(self.f.fileno())) != self.fingerprint
            or self._stat(self.path.stat()) != self.fingerprint
        ):
            raise ValueError("compact release file changed")

    def expert_layout(self, layer, expert):
        self.assert_unchanged()
        if type(layer) is not int or type(expert) is not int or layer < 0 or expert < 0:
            raise ValueError("invalid compact expert ID")
        result = {}
        for target, surface in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            item = self.tensors[f"blk.{layer}.ffn_{surface}_exps.weight"]
            if item["type"] != 107 or len(item["shape"]) != 3:
                raise ValueError("uniform signed FP2S type107 required")
            k, n, experts = item["shape"]
            if k % 32 or expert >= experts:
                raise ValueError("invalid compact expert geometry")
            size = n * (k // 32) * 10
            start = self.data_start + item["offset"] + expert * size
            if start < self.data_start or start + size > self.size:
                raise ValueError("expert range outside GGUF")
            result[target] = dict(shape=(n, k // 32, 10), file_offset=start, bytes=size)
        return result

    def expert(self, layer, expert):
        result = self.expert_layout(layer, expert)
        for item in result.values():
            data = os.pread(self.f.fileno(), item["bytes"], item["file_offset"])
            if len(data) != item["bytes"]:
                raise ValueError("truncated compact expert")
            item.update(data=data, sha256=hashlib.sha256(data).hexdigest())
        self.assert_unchanged()
        return result

    def close(self):
        self.f.close()
