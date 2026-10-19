"""Grouped prefill BMM vs per-group dense adapter, with bounded random weights.

Includes QAT/copies/dispatch. No model/checkpoint IO or model TPS/quality claim.
"""

import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_checkpoint import NativeLinear
from ds41_dense import GroupedOutputProjection
from ds41_vendor import DenseVendorCache
from ds41_grouped_prefill import GroupedPrefill

torch.set_num_threads(32)
torch.manual_seed(4951017)
path = Path("records/grouped-prefill-layout-probe.json")
report = dict(status="running", scope=__doc__, cases=[])
try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        weight = torch.randn(8192, 4096, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.randint(116, 123, (256, 128), device="cuda", dtype=torch.uint8)
        dense = NativeLinear(weight, scales, 8, ops, "random grouped prefill")
        cache = DenseVendorCache(128 << 20, chunk_rows=2048, workspace_bytes=128 << 20)
        dense.vendor_cache = cache
        projection = GroupedOutputProjection(dense, 8)
        candidates = {
            "interleaved": GroupedPrefill(cache, ops=ops),
            "batch_major": GroupedPrefill(cache, ops=ops, batch_major=True),
        }
        for rows in (128, 2048):
            x = torch.randn(1, rows, 8, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
            for layout, value in (("contiguous", x), ("strided", x[:, :, ::2, :])):
                if layout == "strided":
                    # Keep the same released 8-group geometry in a strided owner.
                    owner = torch.empty(
                        1, rows, 16, 4096, device="cuda", dtype=torch.bfloat16
                    )
                    owner[:, :, ::2].copy_(x)
                    value = owner[:, :, ::2]
                expected = projection.native_forward(value)
                for variant, candidate in candidates.items():
                    actual = candidate(projection, value)
                    assert actual is not None
                    error = float(
                        (actual.float() - expected.float()).square().sum()
                        / expected.float().square().sum().clamp_min(1e-30)
                    )
                    assert torch.isfinite(actual).all() and error < 1e-6, error
                    timing = {}
                    for name, call in (
                        ("per_group", lambda: projection.native_forward(value)),
                        ("batched", lambda: candidate(projection, value)),
                    ):
                        times = []
                        for _ in range(3):
                            torch.cuda.synchronize()
                            began = time.monotonic()
                            result = call()
                            torch.cuda.synchronize()
                            times.append((time.monotonic() - began) * 1000)
                        timing[name] = statistics.median(times)
                    report["cases"].append(
                        dict(
                            rows=rows,
                            layout=layout,
                            variant=variant,
                            nmse=error,
                            wall_ms=timing,
                            speedup=timing["per_group"] / timing["batched"],
                            operator=candidate.stats(),
                        )
                    )
                    print(json.dumps(report["cases"][-1]), flush=True)
        cache.set_admission(False)
        assert candidate(projection, x) is None
        cache.set_admission(True)
        cache.set_budget(0, reclaim=True)
        assert candidate(projection, x) is None
        report.update(status="pass", pressure_and_zero_budget_fallback=True)
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    path.write_text(json.dumps(report, indent=2) + "\n")
