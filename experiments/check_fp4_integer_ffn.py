"""Actual source expert FFN: exact integer-dot candidate, no serving dispatch."""

import ctypes
import hashlib
import json
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps

path = Path("build/libds41_fp4_integer_probe.so")
lib = ctypes.CDLL(str(path.resolve()))
prep = lib.ds41_fp4_integer_prepare
prep.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
prep.restype = ctypes.c_int
project = lib.ds41_fp4_integer_project
project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
project.restype = ctypes.c_int
ops = NativeOps()
data = torch.load("cache/gate36-replay-case.pt", map_location="cpu", weights_only=True)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
torch.set_num_threads(32)
torch.manual_seed(4950420)


def projection(dense, value):
    q, s = ops.quantize(value.contiguous())
    rows, k = q.shape
    n = dense.weight.shape[0]
    digits = torch.empty((rows * k // 32 * 24,), device=q.device, dtype=torch.int32)
    out = torch.empty((rows, n), device=q.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    ops._check(prep(q.data_ptr(), digits.data_ptr(), rows, k, stream))
    ops._check(
        project(
            q.data_ptr(),
            digits.data_ptr(),
            s.data_ptr(),
            dense.weight.data_ptr(),
            dense.scale.data_ptr(),
            out.data_ptr(),
            rows,
            n,
            k,
            stream,
        )
    )
    return out


def measure(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    started = time.monotonic()
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    return (time.monotonic() - started) * 1000 / 20


try:
    assert checkpoint.metadata["source_identity"] == data["source_identity"]
    capture = data["captures"][0]
    ids, counts = capture["indices"].flatten().unique(return_counts=True)
    expert = int(ids[counts.argmax()])
    row, slot = torch.where(capture["indices"] == expert)
    x = capture["x"][row].cuda()
    routing = capture["weights"][row, slot, None].cuda()
    matrices = {}
    for name in ("w1", "w3", "w2"):
        dense = checkpoint.linear(
            f'layers.{data["layer"]}.ffn.experts.{expert}.{name}', max_bytes=64 << 20
        )
        matrices[name] = (dense.weight, dense.scale)
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    reference = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )
    candidate = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )
    for name in matrices:
        dense = getattr(candidate, name)
        dense.forward = lambda value, dense=dense: projection(dense, value)
    records = []
    with torch.inference_mode():
        for kind in ("captured", "random"):
            for rows in sorted(set((1, 3, x.shape[0], 32))):
                repeats = (rows + x.shape[0] - 1) // x.shape[0]
                inputs = x.repeat(repeats, 1)[:rows].contiguous()
                weights = routing.repeat(repeats, 1)[:rows].contiguous()
                if kind == "random":
                    inputs = torch.randn_like(inputs) * inputs.float().std()
                expected = reference(inputs, weights)
                actual = candidate(inputs, weights)
                replay = candidate(inputs, weights)
                differences = int(
                    (actual.view(torch.int16) != expected.view(torch.int16)).sum()
                )
                repeated = int(
                    (actual.view(torch.int16) != replay.view(torch.int16)).sum()
                )
                record = dict(
                    kind=kind,
                    rows=rows,
                    bitwise_differences=differences,
                    replay_differences=repeated,
                    elements=actual.numel(),
                )
                if differences or repeated:
                    print(json.dumps(dict(status="FAIL", case=record)), flush=True)
                    raise AssertionError("full FFN differs")
                record["native_wall_ms"] = measure(lambda: reference(inputs, weights))
                record["candidate_wall_ms"] = measure(
                    lambda: candidate(inputs, weights)
                )
                record["speedup"] = (
                    record["native_wall_ms"] / record["candidate_wall_ms"]
                )
                records.append(record)
    print(
        json.dumps(
            dict(
                status="PASS",
                layer=data["layer"],
                expert=expert,
                source_identity=data["source_identity"],
                captured_rows=x.shape[0],
                library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                records=records,
                scope="One actual source expert, captured/repeated and random BF16 inputs; complete FFN wall time includes quantization, preparation, allocations, SwiGLU and routing. No model TPS or serving dispatch qualification.",
            ),
            indent=2,
        )
    )
finally:
    checkpoint.close()
