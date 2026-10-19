"""Bounded liburing byte/latency screen versus validated threaded row reads.

The isolated C++ probe is not a serving reader: no production source-header or
cancellation integration. Queue/setup/GDB startup is separate from read/hash time.
"""

from array import array
import argparse
import os
import json
from pathlib import Path
import sqlite3
import subprocess
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_store import NativeStore

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--cold",
    action="store_true",
    help="file-range DONTNEED hints before each measured case",
)
parser.add_argument("--sweep", action="store_true", help="cold depth32/128/256 sweep")
parser.add_argument(
    "--rolling", action="store_true", help="refill while reads remain in flight"
)
parser.add_argument(
    "--report", type=Path, help="new report destination; refuses overwrites"
)
parser.add_argument(
    "--advice-screen",
    action="store_true",
    help="compare separate threaded descriptors with normal/random advice",
)
parser.add_argument(
    "--coalesce-screen",
    action="store_true",
    help="compare bounded contiguous reads for scales only",
)
parser.add_argument(
    "--store-library", type=Path, help="isolated native store build to qualify"
)
args = parser.parse_args()
if args.coalesce_screen and args.advice_screen:
    parser.error("choose one screen")
if args.sweep and not args.cold:
    parser.error("sweep requires cold mode")
report = dict(
    status="setup",
    scope=__doc__,
    cold_hints=args.cold,
    depth_sweep=args.sweep,
    rolling=args.rolling,
    advice_screen=args.advice_screen,
    coalesce_screen=args.coalesce_screen,
    cases=[],
)
path = Path(
    "records/engram-uring-cold-sweep.json"
    if args.sweep
    else (
        "records/engram-uring-cold.json"
        if args.cold
        else "records/engram-uring-warm.json"
    )
)
if args.report:
    path = args.report
if path.exists():
    parser.error(f"report already exists: {path}; choose --report")


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
if args.store_library:
    checkpoint.store.close()
    checkpoint.store = NativeStore(checkpoint.catalog, args.store_library.resolve())
    report["store_library"] = str(args.store_library.resolve())
try:
    saved = torch.load(
        "cache/engram-real-prefix-65536.pt", map_location="cpu", weights_only=True
    )
    assert saved["source_identity"] == checkpoint.metadata["source_identity"]
    rows = saved["hashes"][:, :, 1].unique(sorted=True)[:65536].tolist()
    row_file = Path("cache/engram-uring-rows.bin")
    with row_file.open("wb") as f:
        array("Q", rows).tofile(f)
    with sqlite3.connect(checkpoint.catalog) as db:
        for kind, width in (("weight", 256), ("scale", 8)):
            if args.coalesce_screen and kind != "scale":
                continue
            name = f"layers.14.engram.embed.{kind}"
            shard, offset, byte_count = db.execute(
                "select shard,offset,bytes from tensors where name=?", (name,)
            ).fetchone()
            source = Path(checkpoint.metadata["source_root"]) / shard
            assert max(rows) < byte_count // width
            reference = checkpoint.store.read_rows(name, width, rows, workers=32)
            expected = reference.metadata["sha256"]
            del reference
            modes = (
                ("thread32", "uring256", "uring256", "thread32")
                if args.cold
                else ("thread32", "uring32", "uring128", "uring256", "thread32")
            )
            if args.sweep:
                modes = ("thread32", "uring32", "uring128", "uring256", "thread32")
            if args.advice_screen:
                modes = (
                    "thread32",
                    "probe-normal",
                    "probe-random",
                    "probe-random",
                    "probe-normal",
                    "thread32",
                )
            if args.coalesce_screen:
                modes = (
                    "thread32",
                    "probe-normal",
                    "merge4096",
                    "merge65536",
                    "merge65536",
                    "probe-normal",
                    "thread32",
                )
            for mode in modes:
                if args.cold:
                    page = os.sysconf("SC_PAGE_SIZE")
                    begin = ((offset + min(rows) * width) // page) * page
                    end = ((offset + (max(rows) + 1) * width + page - 1) // page) * page
                    fd = os.open(source, os.O_RDONLY | os.O_CLOEXEC)
                    try:
                        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                    report["cache_advice"] = dict(
                        scope="only the selected table's row span; clean page cache hint, no file writes",
                        offset=begin,
                        bytes=end - begin,
                    )
                report.update(status="measuring", current_kind=kind, current_mode=mode)
                save()
                before_io = {
                    k: int(v)
                    for k, v in (
                        line.split(":", 1)
                        for line in Path("/proc/self/io").read_text().splitlines()
                    )
                }
                began = time.monotonic()
                if mode == "thread32":
                    result = checkpoint.store.read_rows(name, width, rows, workers=32)
                    seconds = time.monotonic() - began
                    assert result.metadata["sha256"] == expected
                    case = dict(
                        kind=kind,
                        mode=mode,
                        total_native_seconds=seconds,
                        sha256=expected,
                        exact=True,
                        process_io_delta={
                            k: int(v) - before_io[k]
                            for k, v in (
                                line.split(":", 1)
                                for line in Path("/proc/self/io")
                                .read_text()
                                .splitlines()
                            )
                        },
                    )
                    del result
                else:
                    depth = (
                        32
                        if args.advice_screen or args.coalesce_screen
                        else int(mode[5:])
                    )
                    strategy = (
                        "coalesced"
                        if mode.startswith("merge")
                        else (
                            "threaded"
                            if args.advice_screen or args.coalesce_screen
                            else ("rolling" if args.rolling else "batch")
                        )
                    )
                    command = [
                        "gdb",
                        "--batch",
                        "--return-child-result",
                        "-iex",
                        "set debuginfod enabled off",
                        "-ex",
                        "set pagination off",
                        "-ex",
                        "run",
                        "-ex",
                        "thread apply all bt 32",
                        "--args",
                        "build/engram-uring-probe",
                        str(source),
                        str(offset),
                        str(width),
                        str(row_file),
                        str(depth),
                        strategy,
                        "random" if mode == "probe-random" else "normal",
                        mode[5:] if mode.startswith("merge") else "65536",
                    ]
                    done = subprocess.run(
                        command, text=True, capture_output=True, timeout=30
                    )
                    if done.returncode:
                        raise RuntimeError(done.stdout + done.stderr)
                    case = json.loads(
                        next(
                            line
                            for line in done.stdout.splitlines()
                            if line.startswith("{")
                        )
                    )
                    assert case["sha256"] == expected
                    case.update(
                        kind=kind,
                        mode=mode,
                        exact=True,
                        process_seconds=time.monotonic() - began,
                    )
                report["cases"].append(case)
                save()
                print(json.dumps(case), flush=True)
    report.update(
        status="pass", source_identity=saved["source_identity"], rows=len(rows)
    )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    checkpoint.close()
    save()
