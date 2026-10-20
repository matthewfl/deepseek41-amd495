"""Real BF16 compressor weights, random BF16-origin inputs; operator screen only."""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import Bf16Dense
from ds41_f32_projection import FixedF32Projection

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
c = NativeCheckpoint("cache/official-1017.sqlite")
try:
    with torch.inference_mode():
        weights = [
            c.tensor("layers.2.attn.compressor." + name + ".weight", max_bytes=64 << 20)
            for name in ("wkv", "wgate")
        ]
        op = FixedF32Projection(mode="bf16_triton")
        start = time.monotonic()
        op.prepare(weights)
        report["preparation_seconds"] = time.monotonic() - start
        report["identity"] = op.identity
        x = torch.randn(8192, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
        promoted = x.float()
        for name, w in zip(("wkv", "wgate"), weights):
            reference = Bf16Dense(w, output_dtype=torch.float32)
            expected = reference(promoted)
            actual = op.linear(x, w)
            torch.cuda.synchronize()
            delta = actual - expected
            record = dict(
                projection=name,
                shape=list(w.shape),
                input_origin="BF16, losslessly promoted for original F32-input operator",
                output_dtype=str(actual.dtype),
                nmse=float(
                    delta.square().sum() / expected.square().sum().clamp_min(1e-30)
                ),
                bit_exact=torch.equal(actual, expected),
                max_abs=float(delta.abs().max()),
                modes={},
            )
            assert torch.isfinite(actual).all() and record["nmse"] < 1e-8, record
            for row in (0, 127, 128, 8191):
                assert torch.equal(
                    op.linear(x[row : row + 1], w), actual[row : row + 1]
                ), ("row replay", row)
            record["row_replay_exact"] = True
            for label, fn in (
                ("native", lambda: reference(promoted)),
                ("triton", lambda: op.linear(x, w)),
            ):
                warm = fn()
                torch.cuda.synchronize()
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    out = fn()
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - start)
                record["modes"][label] = dict(
                    seconds=samples, median_seconds=statistics.median(samples)
                )
            report["cases"].append(record)
            save()
            print(json.dumps(record), flush=True)
        report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    c.close()
    save()
