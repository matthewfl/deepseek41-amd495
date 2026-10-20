"""Random native-FP4 FFN: small route tile versus existing WMMA and GEMV.

Separate candidate library, resident weights, no model/IO/TPS claim.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_routed_gemv import RoutedGemv

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument(
    "--library",
    type=Path,
    default=Path("build-small-tile/libds41_routed_wmma_probe.so"),
)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
lib = a.library.resolve()
report = dict(
    status="setup",
    scope=__doc__,
    library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        old = RoutedWmma(ops=ops, fp4_decode="pair", route_tile=64)
        new = RoutedWmma(ops=ops, fp4_decode="pair", route_tile=16, library=lib)
        gemv = RoutedGemv(old)
        matrices = {}
        for name, n, k in (("w1", 2304, 5120), ("w3", 2304, 5120), ("w2", 5120, 2304)):
            matrices[name] = (
                [
                    torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
                    for _ in range(24)
                ],
                [
                    torch.full((n, k // 32), 124, device="cuda", dtype=torch.uint8)
                    for _ in range(24)
                ],
            )
        regs = {
            id(b): tuple(
                b.register(*matrices[name], bits=4) for name in ("w1", "w3", "w2")
            )
            for b in (old, new)
        }
        for tokens in (1, 5, 16):
            x = torch.randn(tokens, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
            ids = (
                torch.rand(tokens, 24, device="cuda")
                .topk(6, -1)
                .indices.sort(-1)
                .values
            )
            routing = torch.rand(tokens, 6, device="cuda").softmax(-1) * 1.5
            flat = ids.flatten().cpu().tolist()
            selected = tuple(
                old.register(
                    [matrices[name][0][e] for e in flat],
                    [matrices[name][1][e] for e in flat],
                    bits=4,
                )
                for name in ("w1", "w3", "w2")
            )

            def wmma(b):
                return b.ffn(*regs[id(b)], x, ids, routing)

            def mv():
                return gemv.ffn_rows([selected], x, routing)

            expected = wmma(old)
            actual = wmma(new)
            torch.cuda.synchronize()
            assert torch.equal(actual, expected), "small tile changed WMMA result"
            record = dict(tokens=tokens, wmma_exact=True, modes={})
            for label, fn in (
                ("tile64", lambda: wmma(old)),
                ("tile16", lambda: wmma(new)),
                ("gemv", mv),
            ):
                warm = fn()
                torch.cuda.synchronize()
                delta = warm.float() - expected.float()
                nmse = float(
                    delta.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                )
                assert torch.isfinite(warm).all()
                samples = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    out = fn()
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - start)
                record["modes"][label] = dict(
                    seconds=samples,
                    median_seconds=statistics.median(samples),
                    nmse_vs_wmma=nmse,
                )
            record["projection_gpu_ms"] = {}
            for label, b in (("tile64", old), ("tile16", new)):
                plan = b.prepare(ids, 24)
                activation = b.quantized_input(x)
                projection = regs[id(b)][0]
                target = torch.empty(
                    (tokens * 6, 2304), device="cuda", dtype=torch.bfloat16
                )
                for _ in range(3):
                    b.linear(projection, activation, plan, divisor=6, out=target)
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):
                    b.linear(projection, activation, plan, divisor=6, out=target)
                end.record()
                end.synchronize()
                record["projection_gpu_ms"][label] = start.elapsed_time(end) / 20
            report["cases"].append(record)
            save()
            print(json.dumps(record), flush=True)
    report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
