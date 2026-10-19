"""Standalone packed-FP4 rocWMMA probe; no model load or serving dispatch."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import torch
from ds41_native import NativeOps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--library", type=Path, default=Path("build/libds41_fp4_wmma_probe.so")
)
parser.add_argument("--packed", action="store_true")
parser.add_argument("--repacked", action="store_true")
args = parser.parse_args()
path = args.library
lib = ctypes.CDLL(str(path.resolve()))
fn = (
    lib.ds41_fp4_wmma_repacked
    if args.repacked
    else lib.ds41_fp4_wmma_packed if args.packed else lib.ds41_fp4_wmma
)
fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
fn.restype = ctypes.c_int
ops = NativeOps()
torch.manual_seed(495041)
records = []


def project(q, s, w, ws):
    output = torch.empty((q.shape[0], w.shape[0]), device="cuda", dtype=torch.bfloat16)
    error = fn(
        q.data_ptr(),
        s.data_ptr(),
        w.data_ptr(),
        ws.data_ptr(),
        output.data_ptr(),
        q.shape[0],
        w.shape[0],
        q.shape[1],
        torch.cuda.current_stream().cuda_stream,
    )
    ops._check(error)
    return output


def measure(call):
    for _ in range(3):
        call()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(30):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 30


with torch.inference_mode():
    for n, k, rows, ones in (
        (32, 32, 1, True),
        (96, 128, 1, False),
        (96, 128, 3, False),
        (2304, 5120, 1, False),
        (2304, 5120, 3, False),
        (5120, 2304, 1, False),
        (5120, 2304, 3, False),
    ):
        x = (
            torch.ones(rows, k, device="cuda", dtype=torch.bfloat16)
            if ones
            else torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        )
        q, s = ops.quantize(x)
        w = (
            torch.full((n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
            if ones
            else torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        )
        ws = (
            torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
            if ones
            else torch.randint(120, 131, (n, k // 32), device="cuda", dtype=torch.uint8)
        )
        reference = ops.linear(q, s, w, ws, bits=4)
        candidate_weight = w
        packing_ms = 0
        if args.repacked:
            begin_pack, end_pack = (
                torch.cuda.Event(enable_timing=True) for _ in range(2)
            )
            begin_pack.record()
            candidate_weight = (
                w.reshape(n // 16, 16, k // 32, 2, 8)
                .permute(0, 2, 3, 1, 4)
                .contiguous()
                .reshape(n, k // 2)
            )
            end_pack.record()
            end_pack.synchronize()
            packing_ms = begin_pack.elapsed_time(end_pack)
            assert candidate_weight.numel() == w.numel()
        candidate = project(q, s, candidate_weight, ws)
        torch.cuda.synchronize()
        delta = candidate.float() - reference.float()
        nmse = float(
            delta.square().sum() / reference.float().square().sum().clamp_min(1e-30)
        )
        record = dict(
            packing_gpu_ms=packing_ms,
            n=n,
            k=k,
            rows=rows,
            all_ones=ones,
            nmse=nmse,
            different=int((candidate != reference).sum()),
            elements=reference.numel(),
            max_abs_error=float(delta.abs().max()),
            finite=bool(torch.isfinite(candidate).all()),
        )
        if not record["finite"] or nmse > 1e-5 or (ones and record["different"]):
            print(
                json.dumps(
                    dict(
                        status="FAIL",
                        case=record,
                        first_values=candidate[0, :16].tolist(),
                    )
                ),
                flush=True,
            )
            raise AssertionError("WMMA component failed correctness")
        record["native_ms"] = measure(lambda: ops.linear(q, s, w, ws, bits=4))
        record["wmma_ms"] = measure(lambda: project(q, s, candidate_weight, ws))
        record["speedup"] = record["native_ms"] / record["wmma_ms"]
        records.append(record)
print(
    json.dumps(
        dict(
            status="COMPLETE",
            packed_loads=args.packed or args.repacked,
            repacked_weights=args.repacked,
            library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            rocwmma_revision="48b7db12a9ade97f0b7ab2ff9321ba0cbb4e5b77",
            records=records,
            scope="Synthetic standalone packed source-format projection; quantization excluded equally, F32 dot association may change, no runtime enablement or model quality claim",
        ),
        indent=2,
    )
)
