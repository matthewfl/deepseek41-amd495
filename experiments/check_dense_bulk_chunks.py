"""Large dense prefill chunks: native FP8 weights, bounded BF16 scratch."""

import json
import statistics
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_vendor import DenseVendorCache

checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
records = []
try:
    with torch.inference_mode():
        dense = checkpoint.linear("layers.0.attn.wq_b", max_bytes=128 << 20)
        torch.manual_seed(4951017)
        x = torch.randn(
            8192, dense.weight.shape[1], device="cuda", dtype=torch.bfloat16
        )
        expected = None
        for chunk in (128, 512, 2048):
            cache = DenseVendorCache(
                256 << 20, chunk_rows=chunk, workspace_bytes=512 << 20
            )
            actual = cache.linear(dense, x)
            assert actual is not None
            torch.cuda.synchronize()
            if expected is None:
                expected = actual.clone()
            delta = actual.float() - expected.float()
            nmse = float(
                delta.square().sum() / expected.float().square().sum().clamp_min(1e-30)
            )
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                actual = cache.linear(dense, x)
                torch.cuda.synchronize()
                times.append(time.monotonic() - start)
            records.append(
                dict(
                    chunk_rows=chunk,
                    rows=len(x),
                    n=dense.weight.shape[0],
                    k=dense.weight.shape[1],
                    seconds=statistics.median(times),
                    nmse=nmse,
                    stats=cache.stats(),
                )
            )
            print(json.dumps(records[-1]), flush=True)
            cache.close()
        Path("records/dense-bulk-chunks.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
finally:
    checkpoint.close()
