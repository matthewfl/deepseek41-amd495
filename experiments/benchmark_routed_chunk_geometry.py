"""Resident random native-FP4 layer: screen larger chunks without model or IO."""

import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("report must be new")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
with torch.inference_mode():
    b = RoutedWmma(
        ops=NativeOps(linear_kernel="fp4_integer_fp8_vector"), fp4_decode="pair"
    )
    regs = []
    for n, k in ((2304, 5120), (2304, 5120), (5120, 2304)):
        weights = [
            torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
            for _ in range(384)
        ]
        scales = [
            torch.full((n, k // 32), 124, device="cuda", dtype=torch.uint8)
            for _ in range(384)
        ]
        regs.append(b.register(weights, scales, bits=4))
    x = torch.randn(65536, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
    ids = torch.rand(65536, 384, device="cuda").topk(6, -1).indices
    routes = torch.rand(65536, 6, device="cuda").softmax(-1) * 1.5

    def run(chunk):
        return torch.cat(
            [
                b.ffn(
                    *regs, x[s : s + chunk], ids[s : s + chunk], routes[s : s + chunk]
                )
                for s in range(0, len(x), chunk)
            ]
        )

    expected = None
    for chunk in (32768, 65536):
        report.update(status="warming", chunk=chunk)
        save()
        out = run(chunk)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        if expected is None:
            expected = out
        else:
            assert torch.equal(out, expected), "chunk geometry changed FFN results"
            del out
        samples = []
        peaks = []
        for _ in range(3):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.monotonic()
            out = run(chunk)
            torch.cuda.synchronize()
            samples.append(time.monotonic() - start)
            peaks.append(torch.cuda.max_memory_allocated() - base)
            assert torch.equal(out, expected)
            del out
        case = dict(
            chunk=chunk,
            seconds=samples,
            median_seconds=statistics.median(samples),
            additional_peak_bytes=max(peaks),
            exact=True,
        )
        report["cases"].append(case)
        save()
        print(json.dumps(case), flush=True)
report["status"] = "PASS"
save()
