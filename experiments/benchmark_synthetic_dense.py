"""Matched FP8 vs losslessly expanded BF16 dense projections; no checkpoint IO.

Expansion preserves weight values when the native validator accepts it. F32
accumulation order changes between candidates; low NMSE is not model approval.
"""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_vendor import vendor_linear


def bf16_dot(x, weight):
    return (x.float().unsqueeze(-2) * weight.float()).sum(-1).to(torch.bfloat16)


def measure(call, repeats):
    for _ in range(2):
        call()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(5):
            result = call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 5)
    return statistics.median(times)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, default=Path("records/synthetic-dense.json"))
p.add_argument("--repeats", type=int, default=3)
a = p.parse_args()
if not 1 <= a.repeats <= 10:
    p.error("bounded repeat count required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
quantizer = RoutedWmma(ops=ops)
compiled = torch.compile(
    bf16_dot,
    backend="inductor",
    fullgraph=True,
    dynamic=True,
    options={"triton.cudagraphs": False, "emulate_precision_casts": True},
)
report = dict(status="running", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode():
        for n, k in (
            (1024, 4096),
            (1280, 5120),
            (32768, 1280),
            (2304, 5120),
            (5120, 2304),
            (5120, 8192),
        ):
            w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
            ws = torch.randint(
                116, 123, ((n + 31) // 32, k // 32), device="cuda", dtype=torch.uint8
            )
            begun = time.monotonic()
            expanded = ops.expand_fp8_bf16(w, ws)
            torch.cuda.synchronize()
            assert (
                expanded is not None
            ), "random native weights not representable in BF16"
            expansion_seconds = time.monotonic() - begun
            for rows in (1, 5):
                x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.1
                q, s = ops.quantize(x)
                xq = quantizer.quantized_input(x)
                ref = ops.linear(q, s, w, ws, bits=8)
                record = dict(
                    n=n,
                    k=k,
                    rows=rows,
                    weight_expansion_seconds=expansion_seconds,
                    original_weight_bytes=w.numel() + ws.numel(),
                    derived_bf16_bytes=expanded.numel() * 2,
                    modes={},
                )
                for name, call in (
                    ("native_fp8", lambda: ops.linear(q, s, w, ws, bits=8)),
                    ("native_bf16", lambda: ops.bf16_linear(xq, expanded)),
                    ("vendor_bf16", lambda: vendor_linear(xq, expanded)),
                    ("compiled_bf16", lambda: compiled(xq, expanded)),
                ):
                    begun = time.monotonic()
                    actual = call()
                    torch.cuda.synchronize()
                    first = time.monotonic() - begun
                    error = actual.float() - ref.float()
                    nmse = float(
                        error.square().sum()
                        / ref.float().square().sum().clamp_min(1e-30)
                    )
                    assert torch.isfinite(actual).all() and nmse < 1e-6, (
                        name,
                        n,
                        k,
                        rows,
                        nmse,
                    )
                    record["modes"][name] = dict(
                        warm_gpu_ms=measure(call, a.repeats),
                        first_call_seconds=first,
                        nmse=nmse,
                        exact_values=int((actual == ref).sum()),
                        values=ref.numel(),
                    )
                report["cases"].append(record)
                save()
                print(json.dumps(record), flush=True)
            del w, ws, expanded, x, q, s, xq, ref, actual, error
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
