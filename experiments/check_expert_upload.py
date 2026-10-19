"""Pageable source expert copies: blocking per part versus one completion wait."""

import json
import time
import torch

torch.set_num_threads(32)
torch.manual_seed(4950423)
# Main-model source expert shapes; no checkpoint/model load is necessary.
sources = [
    torch.randint(0, 256, shape, dtype=torch.uint8, device="cpu")
    for n, k in ((2304, 5120), (2304, 5120), (5120, 2304))
    for shape in ((n, k // 2), (n, k // 32))
]
reference = None


def run(nonblocking):
    outputs = [
        source.to(device="cuda", copy=True, non_blocking=nonblocking)
        for source in sources
    ]
    # Keep all external/native-like CPU sources alive through completion.
    torch.cuda.synchronize()
    return outputs


for flag in (False, True):
    outputs = run(flag)
    assert all(torch.equal(a, b.cpu()) for a, b in zip(sources, outputs))
records = []
for flag in (False, True, True, False):
    start = time.monotonic()
    for _ in range(30):
        outputs = run(flag)
    elapsed = time.monotonic() - start
    assert all(torch.equal(a, b.cpu()) for a, b in zip(sources, outputs))
    records.append(
        dict(nonblocking=flag, ms_per_expert=elapsed * 1000 / 30, bytes_exact=True)
    )
old = sum(r["ms_per_expert"] for r in records if not r["nonblocking"])
new = sum(r["ms_per_expert"] for r in records if r["nonblocking"])
print(
    json.dumps(
        dict(
            status="PASS",
            records=records,
            payload_bytes=sum(x.numel() for x in sources),
            speedup=old / new,
            scope="Random pageable CPU buffers matching six source expert parts; allocation/copy/completion wall time, A/B/B/A. Not disk reads, native-owner lifetime qualification or model TPS.",
        ),
        indent=2,
    )
)
