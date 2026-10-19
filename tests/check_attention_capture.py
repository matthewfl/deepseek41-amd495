"""Replay captured sparse attention without loading checkpoint/model weights."""

import argparse
import json
import time
import torch
from ds41_official_kernels import sparse_attn
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--case", required=True)
a = p.parse_args()
case = torch.load(a.case, map_location="cpu", weights_only=True)
rows = []
with vendor_math():
    for name in ("before", "after"):
        q, kv, sink, indices, expected = [x.cuda() for x in case[name]]
        outputs = []
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(4):
            outputs.append(sparse_attn(q, kv, sink, indices, case["scale"]))
        torch.cuda.synchronize()
        error = outputs[0].float() - expected.float()
        rows.append(
            dict(
                capture=name,
                q_shape=list(q.shape),
                kv_shape=list(kv.shape),
                index_shape=list(indices.shape),
                replay_exact=all(torch.equal(outputs[0], x) for x in outputs),
                captured_output_exact=torch.equal(outputs[0], expected),
                captured_nmse=float(
                    error.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                ),
                seconds_per_call=(time.monotonic() - started) / 4,
            )
        )
print(
    json.dumps(dict(rows=rows, source_identity=case["source_identity"]), indent=2),
    flush=True,
)
assert all(x["replay_exact"] for x in rows), "isolated attention replay differs"
