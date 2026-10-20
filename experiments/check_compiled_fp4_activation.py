"""Compile the existing FP4-QAT equations; exact bits and allocation screen only."""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_official_kernels import fp4_act_quant

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
compiled = torch.compile(
    fp4_act_quant, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode():
        patterns = (
            torch.arange(65536, device="cuda", dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        finite = patterns[torch.isfinite(patterns)]
        # Homogeneous groups exercise tiny/large exponents; permutations exercise max/scale selection.
        edges = finite.repeat_interleave(32).reshape(-1, 32)
        mixed = (
            finite[torch.randperm(len(finite), device="cuda")]
            .repeat(32)
            .reshape(-1, 32)
        )
        for label, data in (
            ("finite_patterns", edges),
            ("mixed_patterns", mixed),
            (
                "query_8192",
                torch.randn(1, 8192, 32, 128, device="cuda", dtype=torch.bfloat16)
                * 0.1,
            ),
        ):
            expected = data.clone()
            fp4_act_quant(expected, 32, True)
            actual = data.clone()
            start = time.monotonic()
            compiled(actual, 32, True)
            torch.cuda.synchronize()
            prepare = time.monotonic() - start
            assert torch.equal(
                actual.view(torch.int16), expected.view(torch.int16)
            ), label
            record = dict(
                case=label,
                values=data.numel(),
                bit_exact=True,
                compile_and_first_seconds=prepare,
                modes={},
            )
            for name, fn in (("reference", fp4_act_quant), ("compiled", compiled)):
                work = data.clone()
                samples = []
                peaks = []
                for _ in range(3):
                    work.copy_(data)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    start = time.monotonic()
                    fn(work, 32, True)
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - start)
                    peaks.append(torch.cuda.max_memory_allocated() - base)
                    assert torch.equal(
                        work.view(torch.int16), expected.view(torch.int16)
                    )
                record["modes"][name] = dict(
                    seconds=samples,
                    median_seconds=statistics.median(samples),
                    additional_torch_peak_bytes=max(peaks),
                )
            report["cases"].append(record)
            save()
            print(json.dumps(record), flush=True)
    report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
