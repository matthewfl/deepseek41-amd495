"""Many live DLPack mappings must not retain a descriptor per payload."""

import hashlib
import json
from pathlib import Path
import resource
import tempfile
import torch
from ds41_mapped_weights import MappedFileBytes


def descriptors():
    return len(list(Path("/proc/self/fd").iterdir()))


torch.cuda.init()
original = resource.getrlimit(resource.RLIMIT_NOFILE)
tensors = []
try:
    with tempfile.TemporaryDirectory(dir="cache") as directory:
        path = Path(directory) / "weights.bin"
        payload = bytes(range(256)) * 16
        path.write_bytes(payload)
        first = MappedFileBytes(path, 0, 4096)
        warm = first.tensor()
        first.close()
        assert int(warm.sum().item()) == sum(payload)
        del warm
        torch.cuda.synchronize()
        before = descriptors()
        limit = min(original[1], before + 64)
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, original[1]))
        for _ in range(256):
            mapping = MappedFileBytes(path, 0, 4096)
            try:
                tensors.append(mapping.tensor())
            finally:
                mapping.close()
        after = descriptors()
        assert after <= before + 2, (before, after)
        path.unlink()
        assert int(tensors[-1].sum().item()) == sum(
            payload
        ), "mmap lost file lifetime after close/unlink"
        torch.cuda.synchronize()
        tensors.clear()
        torch.cuda.synchronize()
        result = dict(
            status="PASS",
            live_mappings=256,
            soft_descriptor_limit=limit,
            descriptors_before=before,
            descriptors_with_live_mappings=after,
            descriptor_growth=after - before,
            data_survived_descriptor_close_and_unlink=True,
            library_sha256=hashlib.sha256(
                Path("build/libds41_mapped_weights.so").read_bytes()
            ).hexdigest(),
            scope="small real HIP/DLPack mappings under restricted process FD limit; not full-base residency or throughput",
        )
        Path("records/mapped-descriptor-limit.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result), flush=True)
finally:
    resource.setrlimit(resource.RLIMIT_NOFILE, original)
    tensors.clear()
