"""Prepared real NVMe Engram rows match direct BF16 lookups, including batch tails."""

import argparse
import json
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, default=Path("records/prepared-engram-gpu.json"))
a = p.parse_args()
if a.report.exists():
    p.error("report exists; choose a new --report")
torch.set_num_threads(32)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
disk = DiskEngramEmbedding(
    checkpoint,
    "layers.1.engram.embed",
    workers=32,
    batched_rows=True,
    max_indices=131072,
)
report = dict(status="running", scope=__doc__, cases=[])
try:
    with torch.inference_mode():
        for name, ids in (
            (
                "duplicates_masked",
                torch.tensor([[0, 17, 519, -1, 384006168, 17]], device="cuda"),
            ),
            ("batch_tail", torch.arange(65540, device="cuda").reshape(1, -1)),
        ):
            expected = disk(ids)
            job = disk.prepare(ids, max_bytes=64 << 20)
            assert job is not None
            job.future.result()
            reads = disk.rows_read
            with disk.bind_prepared(job):
                actual = disk(ids)
            torch.cuda.synchronize()
            assert torch.equal(actual, expected)
            assert disk.rows_read == reads, "prepared consume reread source rows"
            assert job.closed and not disk._prepared and not job.parts
            report["cases"].append(
                dict(
                    name=name,
                    exact=True,
                    no_foreground_reread=True,
                    prepared=job.stats(),
                )
            )
        assert disk.prepare(ids, max_bytes=0) is None
        disk.close()
        try:
            disk(torch.tensor([[-1]], device="cuda"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("closed empty-valid lookup accepted")
    report.update(status="pass", zero_budget_denied=True, closed_lookup_rejected=True)
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    disk.close()
    checkpoint.close()
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
