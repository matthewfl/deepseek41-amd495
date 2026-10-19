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
        self.size = self.path.stat().st_size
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

    def expert(self, layer, expert):
        if type(layer) is not int or type(expert) is not int or layer < 0 or expert < 0:
            raise ValueError("invalid compact expert ID")
        result = {}
        for target, surface in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            name = f"blk.{layer}.ffn_{surface}_exps.weight"
            item = self.tensors[name]
            if item["type"] != 107 or len(item["shape"]) != 3:
                raise ValueError("uniform signed FP2S type107 required")
            k, n, experts = item["shape"]
            if k % 32 or expert >= experts:
                raise ValueError("invalid compact expert geometry")
            size = n * (k // 32) * 10
            start = self.data_start + item["offset"] + expert * size
            if start < self.data_start or start + size > self.size:
                raise ValueError("expert range outside GGUF")
            data = os.pread(self.f.fileno(), size, start)
            if len(data) != size:
                raise ValueError("truncated compact expert")
            result[target] = dict(
                shape=(n, k // 32, 10),
                data=data,
                sha256=hashlib.sha256(data).hexdigest(),
                file_offset=start,
            )
        return result

    def close(self):
        self.f.close()


if __name__ == "__main__":
    header = CompactHeader()
    try:
        experts = {k: v for k, v in header.tensors.items() if "_exps.weight" in k}
        kinds = {}
        packed = 0
        for value in experts.values():
            kind = str(value["type"])
            kinds[kind] = kinds.get(kind, 0) + 1
            if value["type"] in (106, 107):
                packed += math.prod(value["shape"]) // 32 * 10
        report = dict(
            path=str(MODEL),
            file_bytes=header.size,
            data_start=header.data_start,
            metadata=header.metadata,
            expert_types=kinds,
            fp2_expert_payload_bytes=packed,
            tensors=experts,
        )
        Path("records/calibrated-resident-base-header.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            json.dumps({k: v for k, v in report.items() if k != "tensors"}), flush=True
        )
    finally:
        header.close()
