"""Small HIP host-mapped file/DLPack ownership and actual compact projection."""

import gc
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time
import torch
from ds41_mapped_weights import MappedFileBytes
from ds41_native import NativeOps
from inspect_resident_base import CompactHeader

records = []
with torch.inference_mode():
    torch.cuda.init()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bytes.bin"
        original = bytes(range(256)) * 1024
        path.write_bytes(original)
        mapping = MappedFileBytes(path, 17, 65536)
        tensor = mapping.tensor((256, 256))
        assert tensor.device.type == "cuda" and tensor.is_contiguous()
        assert bytes(tensor.cpu().flatten().tolist()) == original[17 : 17 + 65536]
        mapping.close()
        assert int(tensor.sum()) == sum(original[17 : 17 + 65536])
        # Private mapping protects the checkpoint from accidental buffer writes.
        tensor[0, 0] = 0
        torch.cuda.synchronize()
        assert path.read_bytes() == original
        del tensor
        gc.collect()
        try:
            mapping.tensor()
        except RuntimeError:
            pass
        else:
            raise AssertionError("closed mapping handle accepted")
        for offset, size in ((-1, 1), (0, 0), (len(original), 1)):
            try:
                MappedFileBytes(path, offset, size)
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError("invalid mapping accepted")
        records.append(
            dict(
                case="owned_private_mapping",
                bytes=65536,
                handle_close_keeps_tensor=True,
                checkpoint_unchanged=True,
                invalid_ranges_rejected=True,
            )
        )
    header = CompactHeader()
    try:
        item = header.expert(36, 76)["w1"]
        source = torch.frombuffer(bytearray(item["data"]), dtype=torch.uint8).reshape(
            item["shape"]
        )
        ordinary = source.cuda()
        ops = NativeOps()
        q, s = ops.quantize(
            torch.randn(1, item["shape"][1] * 32, device="cuda", dtype=torch.bfloat16)
        )
        expected = ops.fp2_linear(q, s, ordinary)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        mapping = MappedFileBytes(header.path, item["file_offset"], source.numel())
        tensor = mapping.tensor(item["shape"])
        extra = torch.cuda.memory_allocated() - before
        mapping.close()
        actual = ops.fp2_linear(q, s, tensor)
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)
        times = {}
        for name, weight in (("device", ordinary), ("host_mapped", tensor)):
            for _ in range(3):
                ops.fp2_linear(q, s, weight)
            torch.cuda.synchronize()
            start = time.monotonic()
            for _ in range(30):
                ops.fp2_linear(q, s, weight)
            torch.cuda.synchronize()
            times[name] = (time.monotonic() - start) / 30
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            actual = ops.fp2_linear(q, s, tensor)
        del tensor
        gc.collect()  # conservative native release must fence the outstanding use.
        stream.synchronize()
        assert torch.equal(actual, expected)
        records.append(
            dict(
                case="actual_fp2_projection",
                layer=36,
                expert=76,
                projection="w1",
                payload_bytes=source.numel(),
                torch_allocator_extra_bytes=extra,
                seconds=times,
                exact=True,
                nondefault_stream_release=True,
                sha256=item["sha256"],
            )
        )
    finally:
        header.close()
report = dict(
    library_sha256=hashlib.sha256(
        Path("build/libds41_mapped_weights.so").read_bytes()
    ).hexdigest(),
    source_sha256=hashlib.sha256(
        Path("src/hip/mapped_weights.hip").read_bytes()
    ).hexdigest(),
    torch=torch.__version__,
    hip=torch.version.hip,
    gpu=torch.cuda.get_device_properties(0).gcnArchName,
    scope="small mapped-file feasibility probe; not full158GiB residency or model TPS; release synchronizes the GPU",
    memlock=list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
    records=records,
)
Path("records/mapped-weights-probe.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report), flush=True)
