"""Exact-output and timing screen for independent-group matrix candidate."""

import argparse
import ctypes
import json
import time
import torch
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--kernel",
    choices=("grouped", "tiled", "tiled2", "tiled8", "tiled16", "tiled_bits"),
    default="grouped",
)
a = p.parse_args()
ops = NativeOps()
fn = getattr(ops.library, "ds41_linear_" + a.kernel)
fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
fn.restype = ctypes.c_int
torch.manual_seed(1843)
results = []
deadline = time.monotonic() + 600
for bits, n, k in [
    (4, 2304, 5120),
    (4, 5120, 2304),
    (8, 1024, 4096),
    (8, 5120, 8192),
    (8, 32768, 1280),
    (4, 19, 96),
    (8, 35, 96),
]:
    for rows in (1, 7):
        assert time.monotonic() < deadline
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, scales = ops.quantize(x)
        if bits == 4:
            w = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        else:
            w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        ws = torch.randint(
            120,
            130,
            (n if bits == 4 else (n + 31) // 32, k // 32),
            device="cuda",
            dtype=torch.uint8,
        )
        ref = ops.linear(q, scales, w, ws, bits=bits)
        got = torch.empty_like(ref)

        def candidate():
            ops._check(
                fn(
                    q.data_ptr(),
                    scales.data_ptr(),
                    w.data_ptr(),
                    ws.data_ptr(),
                    got.data_ptr(),
                    rows,
                    n,
                    k,
                    bits,
                    torch.cuda.current_stream().cuda_stream,
                )
            )

        candidate()
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), (
            bits,
            n,
            k,
            rows,
        )

        def measure(call):
            for _ in range(3):
                call()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(15):
                call()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 15

        def reference():
            ops._check(
                ops.library.ds41_linear(
                    q.data_ptr(),
                    scales.data_ptr(),
                    w.data_ptr(),
                    ws.data_ptr(),
                    got.data_ptr(),
                    rows,
                    n,
                    k,
                    bits,
                    torch.cuda.current_stream().cuda_stream,
                )
            )

        baseline = measure(reference)
        proposed = measure(candidate)
        results.append(
            dict(
                bits=bits,
                n=n,
                k=k,
                rows=rows,
                exact=ref.numel(),
                reference_ms=baseline,
                candidate_ms=proposed,
                speedup=baseline / proposed,
            )
        )
print(
    json.dumps(
        dict(
            status="PASS",
            kernel=a.kernel,
            seed=1843,
            cases=results,
            scope="Synthetic native-format component screen; reference default unchanged; no model TPS claim",
        ),
        indent=2,
    )
)
