"""Real frozen-prefix rows with synthetic independent GEMM lead work.

A component overlap test, not model prefill/TPS. Default comparisons warm both
lookup sets first. Optional cold hints and sequential expert reads test storage
contention; these omit actual expert GPU upload/compute and routing.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import time
from types import SimpleNamespace
import torch
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding
from ds41_engram_prefetch import EngramPrefetch
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=65536)
p.add_argument("--work-repeats", type=int, default=96)
p.add_argument("--cold", action="store_true", help="file-specific DONTNEED hints")
p.add_argument(
    "--staged-lookups",
    action="store_true",
    help="consume layer1 before competing expert reads, layer14 after",
)
p.add_argument(
    "--competing-experts",
    type=int,
    default=0,
    help="read native layer0 experts before consuming Engram",
)
p.add_argument("--report", type=Path, default=Path("records/engram-overlap-64k.json"))
a = p.parse_args()
if not (
    1 <= a.tokens <= 65536
    and 1 <= a.work_repeats <= 128
    and 0 <= a.competing_experts <= 128
):
    p.error("bounded geometry/repeats required")
if a.report.exists():
    p.error("report exists; choose a new --report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(
    status="setup",
    scope=__doc__,
    tokens=a.tokens,
    work_repeats=a.work_repeats,
    cold_hints=a.cold,
    competing_experts=a.competing_experts,
    staged_lookups=a.staged_lookups,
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
        "cache/engram-real-prefix-65536.pt", map_location="cpu", weights_only=True
    )
    assert saved["source_identity"] == checkpoint.metadata["source_identity"]
    root = Path(checkpoint.metadata["source_root"])
    assert (
        saved["hash_source_sha256"]
        == hashlib.sha256((root / "inference/engram.py").read_bytes()).hexdigest()
    )
    hashes = saved["hashes"][:, : a.tokens].to("cuda")
    expert_names = [
        f"layers.0.ffn.experts.{expert}.{projection}.{kind}"
        for expert in range(a.competing_experts)
        for projection in ("w1", "w3", "w2")
        for kind in ("weight", "scale")
    ]
    report["competing_payload_bytes"] = sum(
        checkpoint.info(n)["bytes"] for n in expert_names
    )
    advice_names = expert_names + [
        f"layers.{layer}.engram.embed.{kind}"
        for layer in (1, 14)
        for kind in ("weight", "scale")
    ]
    with sqlite3.connect(checkpoint.catalog) as db:
        advice_ranges = [
            db.execute(
                "select shard,offset,bytes from tensors where name=?", (n,)
            ).fetchone()
            for n in advice_names
        ]

    def cold_hint():
        page = os.sysconf("SC_PAGE_SIZE")
        for shard, offset, size in advice_ranges:
            begin = offset // page * page
            end = (offset + size + page - 1) // page * page
            fd = os.open(root / shard, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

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
        raise TimeoutError("300-second overlap test limit")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(300)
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
            if a.cold:
                cold_hint()
            before = io()
            began = time.monotonic()
            report["status"] = mode
            save()
            context = (
                coordinator.scope(0, a.tokens) if mode == "prefetch" else nullcontext()
            )
            with context:
                ids = hasher()
                actual = {}
                early_lookup = 0.0
                if a.staged_lookups:
                    early_began = time.monotonic()
                    actual[1] = disks[1](ids[:, :, 0, :])
                    torch.cuda.synchronize()
                    early_lookup = time.monotonic() - early_began
                read_began = time.monotonic()
                expert_hashes = {}
                for name in expert_names:
                    part = checkpoint.read(name)
                    expert_hashes[name] = part.metadata["sha256"]
                    del part
                expert_seconds = time.monotonic() - read_began
                if report.get("expert_hashes") is None:
                    report["expert_hashes"] = expert_hashes
                else:
                    assert (
                        expert_hashes == report["expert_hashes"]
                    ), "expert bytes changed"
                for _ in range(a.work_repeats):
                    result = torch.mm(left, right)
                torch.cuda.synchronize()
                lead = time.monotonic() - began
                consume = time.monotonic()
                actual.update(
                    {
                        layer: disks[layer](ids[:, :, i, :])
                        for i, layer in enumerate((1, 14))
                        if layer not in actual
                    }
                )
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
                    expert_read_seconds=expert_seconds,
                    foreground_lookup_seconds=consume + early_lookup,
                    early_lookup_seconds=early_lookup,
                    late_lookup_seconds=consume,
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
