"""Router-sized BF16 weight/F32 input projection: native versus vendor F32.

Random resident inputs and weights, no checkpoint/model load. Derived F32 weight
buffer preserves every BF16 weight exactly; no activation downcast. F32 summation
order differs, so local routing agreement is not model/strict-replay approval.
"""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F
from ds41_dense import Bf16Dense
from ds41_native import NativeOps
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument(
    "--fixed",
    action="store_true",
    help="also check fixed32/128row vendor geometry and row replay",
)
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="setup",
    scope=__doc__,
    fixed=a.fixed,
    float32_matmul_precision=torch.get_float32_matmul_precision(),
    allow_tf32=torch.backends.cuda.matmul.allow_tf32,
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode(), vendor_math():
        weight = (torch.randn(384, 5120, device="cuda") * 0.02).to(torch.bfloat16)
        dense = Bf16Dense(weight, ops=NativeOps())
        expanded = weight.float()
        report["derived_weight_bytes"] = expanded.numel() * expanded.element_size()
        bias = torch.randn(384, device="cuda") * 0.01

        def fixed(values, chunk):
            output = torch.empty(
                values.shape[0], 384, device="cuda", dtype=torch.float32
            )
            for first in range(0, len(values), chunk):
                count = min(chunk, len(values) - first)
                padded = torch.zeros(chunk, 5120, device="cuda", dtype=torch.float32)
                padded[:count].copy_(values[first : first + count])
                output[first : first + count].copy_(F.linear(padded, expanded)[:count])
            return output

        for rows in (128, 2048, 8192):
            x = torch.randn(rows, 5120, device="cuda") * 0.1
            expected = dense(x)
            selected = torch.argsort(
                F.softplus(expected).sqrt() + bias, descending=True, stable=True
            )[:, :6]
            modes = [
                ("native", lambda: dense(x)),
                ("vendor_resident", lambda: F.linear(x, expanded)),
                ("vendor_transient", lambda: F.linear(x, weight.float())),
            ]
            if a.fixed:
                modes.extend(
                    (
                        ("fixed32", lambda: fixed(x, 32)),
                        ("fixed128", lambda: fixed(x, 128)),
                    )
                )
            for mode, call in modes:
                report.update(status="measuring", current_rows=rows, current_mode=mode)
                save()
                output = call()
                torch.cuda.synchronize()
                assert torch.isfinite(output).all()
                error = output - expected
                nmse = float(
                    error.square().sum() / expected.square().sum().clamp_min(1e-30)
                )
                assert nmse < 1e-8
                decisions = torch.argsort(
                    F.softplus(output).sqrt() + bias, descending=True, stable=True
                )[:, :6]
                exact_rows = int((decisions == selected).all(-1).sum())
                repeat = call()
                torch.cuda.synchronize()
                assert torch.equal(output, repeat), "same geometry not repeatable"
                row_replay = None
                if mode.startswith("fixed"):
                    chunk = int(mode[5:])
                    single = torch.cat([fixed(x[i : i + 1], chunk) for i in range(5)])
                    assert torch.equal(
                        single, output[:5]
                    ), "fixed geometry changed row replay"
                    row_replay = True
                del repeat, error, decisions
                gpu, wall = [], []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    began = time.monotonic()
                    start.record()
                    result = call()
                    end.record()
                    end.synchronize()
                    gpu.append(start.elapsed_time(end))
                    wall.append((time.monotonic() - began) * 1000)
                    del result
                ms = statistics.median(gpu)
                case = dict(
                    rows=rows,
                    mode=mode,
                    gpu_ms=ms,
                    wall_ms=statistics.median(wall),
                    nmse=nmse,
                    top6_exact_rows=exact_rows,
                    total_rows=rows,
                    repeat_exact=True,
                    row_replay_exact=row_replay,
                    effective_f32_tflops=rows * 384 * 5120 * 2 / (ms * 1e9),
                )
                report["cases"].append(case)
                save()
                print(json.dumps(case), flush=True)
        report["status"] = "component_pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
