"""Full real64K scale-row set, old/new validated readers; no model/GPU load."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_store import NativeStore

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument(
    "--old-library",
    type=Path,
    default=Path("build/libds41_store_ffi.pre-row-coalesce.so"),
)
p.add_argument(
    "--new-library", type=Path, default=Path("build-row-coalesce/libds41_store_ffi.so")
)
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
stores = {}
report = dict(status="setup", scope=__doc__, cases=[])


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


try:
    saved = torch.load(
        "cache/engram-real-prefix-65536.pt", map_location="cpu", weights_only=True
    )
    assert saved["source_identity"] == checkpoint.metadata["source_identity"]
    root = Path(checkpoint.metadata["source_root"])
    assert (
        hashlib.sha256((root / "inference/engram.py").read_bytes()).hexdigest()
        == saved["hash_source_sha256"]
    )
    rows = saved["hashes"][:, :, 1].unique(sorted=True).tolist()
    libraries = {"old": a.old_library, "new": a.new_library}
    report.update(
        source_identity=saved["source_identity"],
        rows=len(rows),
        libraries={
            k: dict(
                path=str(v.resolve()), sha256=hashlib.sha256(v.read_bytes()).hexdigest()
            )
            for k, v in libraries.items()
        },
    )
    for k, v in libraries.items():
        stores[k] = NativeStore(checkpoint.catalog, v.resolve())
    name = "layers.14.engram.embed.scale"
    with sqlite3.connect(checkpoint.catalog) as db:
        shard, offset, size = db.execute(
            "select shard,offset,bytes from tensors where name=?", (name,)
        ).fetchone()
    page = os.sysconf("SC_PAGE_SIZE")
    begin = offset // page * page
    end = (offset + size + page - 1) // page * page
    expected = None
    for mode in ("old", "new", "new", "old"):
        fd = os.open(root / shard, os.O_RDONLY | os.O_CLOEXEC)
        try:
            os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        report.update(status="measuring", current=mode)
        save()
        before = io()
        started = time.monotonic()
        digests = []
        for first in range(0, len(rows), 65536):
            part = stores[mode].read_rows(
                name, 8, rows[first : first + 65536], workers=32
            )
            digests.append(part.metadata["sha256"])
            del part
        elapsed = time.monotonic() - started
        if expected is None:
            expected = digests
        assert digests == expected
        case = dict(
            mode=mode,
            seconds=elapsed,
            digests=digests,
            exact=True,
            process_io_delta={k: v - before[k] for k, v in io().items()},
        )
        report["cases"].append(case)
        save()
        print(json.dumps(case), flush=True)
    report["status"] = "pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    for store in stores.values():
        store.close()
    checkpoint.close()
    save()
