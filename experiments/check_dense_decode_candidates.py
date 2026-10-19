"""Full-QAT small-batch FP8 projection probe using the grouped adapter at G=1.

Random native weights only. No runtime binding, model quality or model TPS claim.
Tests whether the existing grouped autotuner is worth extending to dense layers.
"""

import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_checkpoint import NativeLinear
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode

torch.set_num_threads(32)
torch.manual_seed(4951017)
path = Path("records/dense-decode-candidates.json")
report = dict(status="running", scope=__doc__, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def measure(call):
    samples = []
    for _ in range(3):
        torch.cuda.synchronize()
        began = time.monotonic()
        for _ in range(3):
            result = call()
        torch.cuda.synchronize()
        samples.append((time.monotonic() - began) * 1000 / 3)
    return statistics.median(samples)


save()
try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        for name, n, k in (
            ("wq_a", 1280, 5120),
            ("wq_b", 32768, 1280),
            ("wkv", 512, 5120),
            ("wo_b", 5120, 8192),
        ):
            weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
            scales = torch.randint(
                116, 123, (n // 32, k // 32), device="cuda", dtype=torch.uint8
            )
            dense = NativeLinear(weight, scales, 8, ops, "synthetic")
            grouped = GroupedOutputProjection(dense, 1)
            backend = GroupedDecode(128 << 20, ops=ops)
            try:
                for rows in (1, 5):
                    x = (
                        torch.randn(1, rows, 1, k, device="cuda", dtype=torch.bfloat16)
                        * 0.1
                    )
                    grouped.decode_executor = None
                    reference = grouped(x)
                    grouped.decode_executor = backend
                    began = time.monotonic()
                    result = grouped(x)
                    torch.cuda.synchronize()
                    first = time.monotonic() - began
                    error = float(
                        (result.float() - reference.float()).square().sum()
                        / reference.float().square().sum().clamp_min(1e-30)
                    )
                    assert torch.isfinite(result).all() and error < 1e-6
                    measured = {"native": [], "autotuned": []}
                    for mode in ("native", "autotuned", "autotuned", "native"):
                        grouped.decode_executor = (
                            backend if mode == "autotuned" else None
                        )
                        measured[mode].append(measure(lambda: grouped(x)))
                    case = dict(
                        name=name,
                        n=n,
                        k=k,
                        rows=rows,
                        nmse=error,
                        first_autotuned_seconds=first,
                        wall_ms={
                            key: statistics.median(value)
                            for key, value in measured.items()
                        },
                    )
                    case["wall_speedup"] = (
                        case["wall_ms"]["native"] / case["wall_ms"]["autotuned"]
                    )
                    case["decision"] = backend.stats()["decisions"][-1]
                    report["cases"].append(case)
                    save()
                    print(json.dumps(case), flush=True)
            finally:
                grouped.decode_executor = None
                backend.close()
            del backend, grouped, dense, weight, scales
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
