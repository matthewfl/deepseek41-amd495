"""HC fusion numerics and allocation peaks on random tensors, no model loading."""

import json
from pathlib import Path
import time
import torch
from ds41_hc_fused import FusedHC
from ds41_compiled import hc_pre, hc_post

torch.set_num_threads(32)
torch.manual_seed(4951017)
backend = FusedHC()
records = []
for rows, hc, dim in (
    (1, 4, 5120),
    (17, 2, 128),
    (128, 4, 5120),
    (257, 4, 5120),
    (65536, 4, 5120),
):
    residual = torch.randn(1, rows, hc, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    x = torch.randn(1, rows, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    pre = torch.randn(1, rows, hc, device="cuda", dtype=torch.float32) * 0.2
    post = torch.randn_like(pre) * 0.2
    comb = torch.randn(1, rows, hc, hc, device="cuda", dtype=torch.float32) * 0.2
    for name, reference, candidate in (
        ("pre", lambda: hc_pre(residual, pre), lambda: backend.pre(residual, pre)),
        (
            "post",
            lambda: hc_post(x, residual, post, comb),
            lambda: backend.post(x, residual, post, comb),
        ),
    ):
        with torch.inference_mode():
            started = time.monotonic()
            actual = candidate()
            torch.cuda.synchronize()
            compile_seconds = time.monotonic() - started
            expected = reference()
            assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
            error = expected.float() - actual.float()
            record = dict(
                rows=rows,
                hc=hc,
                dim=dim,
                operation=name,
                compile_first_call_seconds=compile_seconds,
                nmse=float(
                    error.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                ),
                max_abs_error=float(error.abs().max()),
                exact_values=int((expected == actual).sum()),
                values=expected.numel(),
            )
            del expected, actual, error
            metrics = {}
            for mode, fn in (("eager", reference), ("compiled", candidate)):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                output = fn()
                end.record()
                end.synchronize()
                metrics[mode] = dict(
                    gpu_region_ms=start.elapsed_time(end),
                    extra_peak_bytes=torch.cuda.max_memory_allocated() - before,
                )
                del output
            record["metrics"] = metrics
            records.append(record)
            print(json.dumps(record), flush=True)
            assert record["exact_values"] == record["values"]
            assert torch.equal(candidate(), candidate())
    del residual, x, pre, post, comb
Path("records/fused-hc.json").write_text(
    json.dumps(
        dict(
            status="pass",
            scope=__doc__,
            options=dict(emulate_precision_casts=True),
            cases=records,
        ),
        indent=2,
    )
    + "\n"
)
