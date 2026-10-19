"""Real frozen-prefix rows with synthetic independent GEMM lead work.

A component overlap test, not model prefill/TPS. Timed comparisons warm both
lookup sets first, report actual disk reads, and hold lead GEMMs identical.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace
import torch
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding
from ds41_engram_prefetch import EngramPrefetch
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=65536)
p.add_argument("--work-repeats", type=int, default=96)
p.add_argument("--report", type=Path, default=Path("records/engram-overlap-64k.json"))
a = p.parse_args()
if not (1 <= a.tokens <= 65536 and 1 <= a.work_repeats <= 128):
    p.error("bounded geometry/repeats required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(
    status="setup",
    scope=__doc__,
    tokens=a.tokens,
    work_repeats=a.work_repeats,
    cases=[],
)


def io():
    return {
        k: int(v)
        for k, v in (
            line.split(":", 1)
            for line in Path("/proc/self/io").read_text().splitlines()
        )
    }


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


coordinator = None
disks = {}
try:
    saved = torch.load(
        f"cache/engram-real-prefix-{a.tokens}.pt", map_location="cpu", weights_only=True
    )
    assert saved["source_identity"] == checkpoint.metadata["source_identity"]
    root = Path(checkpoint.metadata["source_root"])
    assert (
        saved["hash_source_sha256"]
        == hashlib.sha256((root / "inference/engram.py").read_bytes()).hexdigest()
    )
    hashes = saved["hashes"].to("cuda")

    class Hash(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layout = SimpleNamespace(layer_ids=(1, 14))

        def forward(self):
            return hashes

    hasher = Hash()
    disks = {
        layer: DiskEngramEmbedding(
            checkpoint,
            f"layers.{layer}.engram.embed",
            workers=32,
            batched_rows=True,
            max_indices=a.tokens * 24,
        )
        for layer in (1, 14)
    }
    coordinator = EngramPrefetch(hasher, disks, min_tokens=1)

    def deadline(signum, frame):
        raise TimeoutError("90-second overlap test limit")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(90)
    with torch.inference_mode(), vendor_math():
        before = io()
        began = time.monotonic()
        expected = {
            layer: disks[layer](hashes[:, :, i, :]) for i, layer in enumerate((1, 14))
        }
        torch.cuda.synchronize()
        report["lookup_warmup"] = dict(
            seconds=time.monotonic() - began,
            process_io_delta={k: v - before[k] for k, v in io().items()},
        )
        left = torch.randn(2048, 8192, device="cuda", dtype=torch.bfloat16)
        right = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
        torch.mm(left, right)
        torch.cuda.synchronize()
        for mode in ("serial", "prefetch", "prefetch", "serial"):
            torch.cuda.synchronize()
            before = io()
            began = time.monotonic()
            report["status"] = mode
            save()
            context = (
                coordinator.scope(0, a.tokens) if mode == "prefetch" else nullcontext()
            )
            with context:
                ids = hasher()
                for _ in range(a.work_repeats):
                    result = torch.mm(left, right)
                torch.cuda.synchronize()
                lead = time.monotonic() - began
                consume = time.monotonic()
                actual = {
                    layer: disks[layer](ids[:, :, i, :])
                    for i, layer in enumerate((1, 14))
                }
                torch.cuda.synchronize()
                consume = time.monotonic() - consume
            elapsed = time.monotonic() - began
            assert all(torch.equal(actual[k], expected[k]) for k in expected)
            assert all(
                not d._prepared and d._bound_prepared is None for d in disks.values()
            )
            report["cases"].append(
                dict(
                    mode=mode,
                    seconds=elapsed,
                    lead_seconds=lead,
                    foreground_lookup_seconds=consume,
                    outputs_exact=True,
                    process_io_delta={k: v - before[k] for k, v in io().items()},
                    prefetch=coordinator.stats() if mode == "prefetch" else None,
                )
            )
            save()
            print(json.dumps(report["cases"][-1]), flush=True)
        report.update(status="pass", source_identity=saved["source_identity"])
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    signal.alarm(0)
    if coordinator is not None:
        coordinator.close()
    for disk in disks.values():
        disk.close()
    checkpoint.close()
    save()
