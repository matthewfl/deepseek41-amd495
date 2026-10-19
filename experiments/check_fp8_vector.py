"""Packed adjacent FP8 loads, original bytes and exact reduction-tree screen."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import torch
from ds41_native import NativeOps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--library", type=Path, default=Path("build/libds41_fp8_vector_probe.so")
)
args = parser.parse_args()
torch.manual_seed(4951020)
lib = ctypes.CDLL(str(args.library.resolve()))
fn = lib.ds41_fp8_vector
fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
fn.restype = ctypes.c_int
ops = NativeOps(linear_kernel="fp8_tiled")
base = ops.library.ds41_linear_tiled
base.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
base.restype = ctypes.c_int


def measure(call):
    for _ in range(3):
        call()
    times = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(15):
            call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 15)
    return statistics.median(times)


records = []
with torch.inference_mode():
    for n, k, rows, raw in (
        (35, 96, 7, True),
        (35, 96, 7, "scales"),
        (256, 64, 256, "codes"),
        (1024, 4096, 1, False),
        (1024, 4096, 7, False),
        (5120, 8192, 1, False),
        (5120, 8192, 7, False),
        (32768, 1280, 1, False),
        (2304, 5120, 1, False),
        (2304, 5120, 16, False),
        (5120, 2304, 1, False),
        (25600, 6144, 1, False),
    ):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, scales = ops.quantize(x)
        w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        ws = torch.randint(
            120, 131, ((n + 31) // 32, k // 32), device="cuda", dtype=torch.uint8
        )
        if raw:
            q = torch.randint(0, 256, (rows, k), device="cuda", dtype=torch.uint8)
            w = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
            if raw == "codes":
                q = (
                    torch.arange(256, device="cuda", dtype=torch.int32)
                    .to(torch.uint8)[:, None]
                    .expand(rows, k)
                    .contiguous()
                )
                w = (
                    torch.arange(256, device="cuda", dtype=torch.int32)
                    .to(torch.uint8)[:, None]
                    .expand(n, k)
                    .contiguous()
                )
            else:
                q[(q & 127) == 127] = 0
                w[(w & 127) == 127] = 0
            q, w = q.view(torch.float8_e4m3fn), w.view(torch.float8_e4m3fn)
            if raw == "scales":
                scales[:, 0] = 0
                scales[:, 1] = 254
                ws[:, 0] = 254
                ws[:, 1] = 0
                ws[0, 0] = 255
        reference = ops.linear(q, scales, w, ws, bits=8)
        got = torch.empty_like(reference)
        stream = torch.cuda.current_stream().cuda_stream
        common = [
            q.data_ptr(),
            scales.data_ptr(),
            w.data_ptr(),
            ws.data_ptr(),
            got.data_ptr(),
            rows,
            n,
            k,
        ]

        def baseline():
            ops._check(base(*common, 8, stream))

        baseline_ms = measure(baseline)
        for tile in (1, 2, 4, 8):

            def candidate():
                ops._check(fn(*common, tile, stream))

            candidate()
            exact = torch.equal(reference.view(torch.int16), got.view(torch.int16))
            assert exact, (
                n,
                k,
                rows,
                raw,
                tile,
                int((reference.view(torch.int16) != got.view(torch.int16)).sum()),
            )
            candidate_ms = measure(candidate)
            records.append(
                dict(
                    n=n,
                    k=k,
                    rows=rows,
                    raw=raw,
                    tile=tile,
                    exact=exact,
                    tiled4_ms=baseline_ms,
                    candidate_ms=candidate_ms,
                    speedup=baseline_ms / candidate_ms,
                )
            )
            print(json.dumps(dict(progress=records[-1])), flush=True)
print(
    json.dumps(
        dict(
            status="PASS",
            records=records,
            library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
            native_library_sha256=hashlib.sha256(
                Path(ops.library._name).read_bytes()
            ).hexdigest(),
            scope="Synthetic FP8 GEMV only; preallocated output, quantization excluded, source packed bytes unchanged. Not model TPS or broad qualification.",
        ),
        indent=2,
    )
)
