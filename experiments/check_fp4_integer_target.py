"""Short source-format model replay using an isolated experimental FP4 adapter."""

import ctypes
import argparse
import json
import time
from pathlib import Path
import torch
from ds41_model import TargetRuntime

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime-dispatch", action="store_true")
parser.add_argument(
    "--profile", choices=("fp4_integer", "fp4_integer_fp8_tiled"), default="fp4_integer"
)
args = parser.parse_args()

lib = ctypes.CDLL(str(Path("build/libds41_fp4_integer_probe.so").resolve()))
prep = lib.ds41_fp4_integer_prepare
prep.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
prep.restype = ctypes.c_int
project = lib.ds41_fp4_integer_project
project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
project.restype = ctypes.c_int
r = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=128,
    expert_budget=64 << 30,
    stable_routing=True,
)
original = r.pool.ops.linear
enabled = False
calls = 0


def linear(q, s, w, ws, *, bits):
    global calls
    if args.runtime_dispatch:
        if enabled and bits == 4:
            calls += 1
        return original(q, s, w, ws, bits=bits)
    if not enabled or bits != 4:
        return original(q, s, w, ws, bits=bits)
    # This adapter is limited to the pool's already-validated source FP4 experts.
    k = q.shape[-1]
    rows = q.numel() // k
    n = w.shape[0]
    stream = r.pool.ops._validate([q, s, w, ws])
    digits = torch.empty((rows * k // 32 * 24,), device=q.device, dtype=torch.int32)
    output = torch.empty((*q.shape[:-1], n), device=q.device, dtype=torch.bfloat16)
    r.pool.ops._check(prep(q.data_ptr(), digits.data_ptr(), rows, k, stream))
    r.pool.ops._check(
        project(
            q.data_ptr(),
            digits.data_ptr(),
            s.data_ptr(),
            w.data_ptr(),
            ws.data_ptr(),
            output.data_ptr(),
            rows,
            n,
            k,
            stream,
        )
    )
    calls += 1
    return output


r.pool.ops.linear = linear
try:
    ids = torch.tensor(
        [
            r.tokenizer.encode(
                "Count from one to twenty, separated by commas:",
                add_special_tokens=True,
            )
        ],
        device="cuda",
    )
    records = []
    reference = None
    for mode in ("reference", "integer", "integer", "reference"):
        enabled = mode == "integer"
        r.reset()
        if args.runtime_dispatch:
            r.set_native_linear_kernel(args.profile if enabled else "reference")
        before = r.pool.stats()["loads"]
        before_calls = calls
        tokens, logits, times = [], [], []
        value = ids
        for step in range(6):
            torch.cuda.synchronize()
            start = time.monotonic()
            output, score, _ = r.forward(value, r.position)
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
            tokens.append(int(output.item()))
            logits.append(score.cpu())
            value = output.reshape(1, 1)
        if reference is None:
            reference = logits
        exact = all(torch.equal(x, y) for x, y in zip(reference, logits))
        record = dict(
            mode=mode,
            tokens=tokens,
            logits_exact=exact,
            expert_loads=r.pool.stats()["loads"] - before,
            candidate_calls=calls - before_calls,
            prefill_seconds=times[0],
            prefill_tps=ids.shape[1] / times[0],
            decode_step_seconds=times[1:],
            decode_tps=5 / sum(times[1:]),
        )
        records.append(record)
        print(json.dumps(dict(progress=record)), flush=True)
        assert exact, "model replay logits changed"
    assert all(
        row["candidate_calls"] > 0 for row in records if row["mode"] == "integer"
    )
    assert all(
        row["expert_loads"] == 0 for row in records[1:]
    ), "warm working set not resident"
    print(
        json.dumps(
            dict(
                status="PASS",
                runtime_dispatch=args.runtime_dispatch,
                profile=args.profile,
                input_tokens=ids.shape[1],
                records=records,
                source_identity=r.checkpoint.metadata["source_identity"],
                scope="Short single-stream native target replay, stable routing, six output positions. First reference cold, subsequent warm. Experimental adapter only, no HTTP/MTP/mixed-tier acceptance.",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    r.pool.ops.linear = original
    r.close()
