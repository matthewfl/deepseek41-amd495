"""Resident random attention: score reuse versus the unchanged split-output kernel."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_attention_kernel import sparse_attn as reference
from ds41_attention_full_output import sparse_attn as full_output

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--head-tile", type=int, choices=(16, 32), default=32)
p.add_argument("--variant", choices=("halves", "quad"), default="halves")
a = p.parse_args()
if a.variant == "quad":
    from attention_full_output_quad import sparse_attn as full_output


def candidate(*args):
    return full_output(*args, head_tile=a.head_tile)


if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="setup",
    scope=__doc__,
    head_tile=a.head_tile,
    variant=a.variant,
    sources={
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (
            "python/ds41_attention_full_output.py",
            "experiments/attention_full_output_quad.py",
            "python/ds41_attention_kernel.py",
        )
    },
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode():
        kv = torch.randn(1, 65536, 512, device="cuda", dtype=torch.bfloat16) * 0.1
        sink = torch.randn(64, device="cuda", dtype=torch.float32) * 0.1
        for rows, topk in ((1, 640), (17, 129), (8192, 128), (8192, 640)):
            q = torch.randn(1, rows, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
            ids = torch.randint(
                0, 65536, (1, rows, topk), device="cuda", dtype=torch.int32
            )
            ids[..., ::17] = -1
            start = time.monotonic()
            expected = reference(q, kv, sink, ids, 512**-0.5)
            actual = candidate(q, kv, sink, ids, 512**-0.5)
            torch.cuda.synchronize()
            prepare = time.monotonic() - start
            assert torch.isfinite(actual).all()
            delta = actual.float() - expected.float()
            record = dict(
                rows=rows,
                topk=topk,
                compile_and_first_seconds=prepare,
                bit_exact=torch.equal(
                    actual.view(torch.int16), expected.view(torch.int16)
                ),
                nmse=float(
                    delta.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                ),
                max_abs=float(delta.abs().max()),
                modes={},
            )
            assert record["nmse"] < 1e-8, record
            if rows > 1:
                selected = sorted(set((0, min(16, rows - 1), rows - 1)))
                for row in selected:
                    replay = candidate(
                        q[:, row : row + 1].contiguous(),
                        kv,
                        sink,
                        ids[:, row : row + 1].contiguous(),
                        512**-0.5,
                    )
                    assert torch.equal(
                        replay.view(torch.int16),
                        actual[:, row : row + 1].view(torch.int16),
                    ), ("row replay", rows, topk, row)
                record["row_replay_exact"] = selected
            for label, fn in (("split", reference), ("full", candidate)):
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    out = fn(q, kv, sink, ids, 512**-0.5)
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
    save()
