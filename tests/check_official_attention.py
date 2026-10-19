"""Qualify released TileLang attention on a saved real input, without model load."""

import argparse
import importlib.util
import json
import time
from pathlib import Path
import torch
from ds41_official_kernels import sparse_attn
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--case", required=True)
p.add_argument("--source", type=Path, required=True)
a = p.parse_args()
spec = importlib.util.spec_from_file_location(
    "ds41_attention_probe", a.source / "inference/kernel.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
case = torch.load(a.case, map_location="cpu", weights_only=True)
rows = []
with vendor_math():
    for name in ("before", "after"):
        q, kv, sink, indices, expected = [x.cuda() for x in case[name]]
        started = time.monotonic()
        candidate = module.sparse_attn(q, kv, sink, indices, case["scale"])
        torch.cuda.synchronize()
        cold = time.monotonic() - started
        times = {}
        for label, fn in [("reference", sparse_attn), ("official", module.sparse_attn)]:
            fn(q, kv, sink, indices, case["scale"])
            torch.cuda.synchronize()
            started = time.monotonic()
            for _ in range(20):
                actual = fn(q, kv, sink, indices, case["scale"])
            torch.cuda.synchronize()
            times[label] = (time.monotonic() - started) / 20
            if label == "official":
                replay = torch.equal(actual, candidate)
        error = candidate.float() - expected.float()
        rows.append(
            dict(
                capture=name,
                cold_seconds=cold,
                seconds=times,
                replay_exact=replay,
                captured_exact=torch.equal(candidate, expected),
                nmse=float(
                    error.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                ),
                max_abs=float(error.abs().max()),
            )
        )
print(
    json.dumps(dict(rows=rows, source_identity=case["source_identity"]), indent=2),
    flush=True,
)
assert all(
    x["replay_exact"] and x["nmse"] < 1e-4 for x in rows
), "attention qualification failed"
