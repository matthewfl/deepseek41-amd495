"""GPU selection equality and warm timing, without loading model weights."""

import json
from pathlib import Path
import torch
from ds41_index_topk import StableIndexTopK

torch.set_num_threads(32)
torch.manual_seed(495)
selector = StableIndexTopK()
records = []
with torch.inference_mode():
    for rows, keys, k in ((1, 257, 8), (17, 8192, 512), (128, 65536, 512)):
        score = (
            torch.randint(-31, 32, (1, rows, keys), device="cuda").float() / 8
        ).bfloat16()
        score[..., ::19] = -torch.inf
        expected = (
            score.argsort(dim=-1, descending=True, stable=True)[..., :k].sort(-1).values
        )
        actual = selector(score, k)
        torch.cuda.synchronize()
        assert torch.equal(expected, actual)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(5):
            actual = selector(score, k)
        end.record()
        end.synchronize()
        records.append(
            dict(
                rows=rows,
                keys=keys,
                k=k,
                exact=True,
                warm_gpu_ms=start.elapsed_time(end) / 5,
            )
        )
report = dict(status="pass", scope=__doc__, cases=records, selector=selector.stats())
Path("records/index-topk-gpu.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
