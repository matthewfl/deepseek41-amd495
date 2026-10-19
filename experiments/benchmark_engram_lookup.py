"""Actual frozen-prefix Engram lookups without loading model/core weights.

Separates native weight/scale row-read spans from full lookup wall time. Includes
source validation/hash work in reads; this is not raw SSD bandwidth or model TPS.
"""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
import torch
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=65536)
p.add_argument("--layers", type=int, nargs="+", choices=(1, 14), default=(14,))
p.add_argument("--report", type=Path, default=Path("records/engram-lookup-64k.json"))
a = p.parse_args()
if not 1 <= a.tokens <= 65536:
    p.error("tokens must be1..65536")
torch.set_num_threads(32)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
root = Path(checkpoint.metadata["source_root"])
sys.path.insert(0, str(root / "inference"))
from engram import EngramLayout, NgramHashState
from transformers import AutoTokenizer

report = dict(status="setup", scope=__doc__, tokens=a.tokens, cases=[], reads=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


def io():
    return {
        k: int(v)
        for k, v in (
            line.split(":", 1)
            for line in Path("/proc/self/io").read_text().splitlines()
        )
    }


save()
disk = None
original_read = checkpoint.store.read_rows
try:
    setup = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    text = Path(
        "/home/llm-server/llm-lab/benchmarks/prompts/ds41/source-review-64k.txt"
    ).read_text()
    encoded = tokenizer.encode(text, add_special_tokens=True)[: a.tokens]
    assert len(encoded) == a.tokens
    config = json.loads((root / "inference/config.json").read_text())
    config.update(max_seq_len=a.tokens, max_batch_size=1)
    args = SimpleNamespace(**config)
    with torch.device("cpu"):
        hasher = NgramHashState(args, EngramLayout.from_args(args), tokenizer)
        hashes = hasher(torch.tensor([encoded], dtype=torch.int64), 0)
    source_identity = checkpoint.metadata["source_identity"]
    report.update(
        setup_seconds=time.monotonic() - setup,
        source_identity=source_identity,
        prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_ids_sha256=hashlib.sha256(
            torch.tensor(encoded, dtype=torch.int64).numpy().tobytes()
        ).hexdigest(),
        hash_source_sha256=hashlib.sha256(
            (root / "inference/engram.py").read_bytes()
        ).hexdigest(),
    )
    capture = Path(f"cache/engram-real-prefix-{a.tokens}.pt")
    torch.save(
        dict(
            source_identity=source_identity,
            hashes=hashes,
            token_ids=encoded,
            hash_source_sha256=report["hash_source_sha256"],
        ),
        capture,
    )
    report["ids_capture"] = str(capture)

    def measured_read(name, row_bytes, rows, **kw):
        before = io()
        began = time.monotonic()
        result = original_read(name, row_bytes, rows, **kw)
        report["reads"].append(
            dict(
                name=name,
                rows=len(rows),
                row_bytes=row_bytes,
                seconds=time.monotonic() - began,
                process_io_delta={k: v - before[k] for k, v in io().items()},
            )
        )
        save()
        return result

    checkpoint.store.read_rows = measured_read

    def deadline(signum, frame):
        raise TimeoutError("90-second lookup inference limit")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(90)
    with torch.inference_mode():
        for layer in a.layers:
            ids = hashes[:, :, config["engram_layer_ids"].index(layer)].to("cuda")
            disk = DiskEngramEmbedding(
                checkpoint,
                f"layers.{layer}.engram.embed",
                workers=32,
                max_indices=ids.numel(),
                batched_rows=True,
            )
            unique = int(ids.unique().numel())
            expected = None
            for repeat in range(2):
                torch.cuda.synchronize()
                before = io()
                read_first = len(report["reads"])
                report.update(
                    status="lookup", current_layer=layer, current_repeat=repeat
                )
                save()
                began = time.monotonic()
                actual = disk(ids)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - began
                if expected is not None:
                    assert torch.equal(
                        actual, expected
                    ), "lookup replay changed BF16 rows"
                else:
                    expected = actual
                case = dict(
                    layer=layer,
                    repeat=repeat,
                    seconds=elapsed,
                    unique_rows=unique,
                    output_bytes=actual.numel() * actual.element_size(),
                    read_range=[read_first, len(report["reads"])],
                    process_io_delta={k: v - before[k] for k, v in io().items()},
                    replay_exact=repeat == 1,
                )
                report["cases"].append(case)
                save()
                print(json.dumps(case), flush=True)
            disk.close()
            disk = None
    report["status"] = "pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    signal.alarm(0)
    if disk is not None:
        disk.close()
    checkpoint.store.read_rows = original_read
    checkpoint.close()
    save()
