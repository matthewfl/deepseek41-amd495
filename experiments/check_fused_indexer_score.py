"""Compare fused index scoring with BF16 Torch equations on FP4-QAT/random data."""

import json
from pathlib import Path
import torch
from ds41_indexer_score import FusedIndexerScore
from ds41_official_kernels import fp4_act_quant
from ds41_vendor import vendor_math

torch.set_num_threads(32)
torch.manual_seed(4951017)
backend = FusedIndexerScore()
records = []
for batch, rows, keys, heads, first, ratio, qat in (
    (1, 17, 129, 4, 0, 2, True),
    (2, 33, 127, 8, 19, 1, True),
    (1, 65, 257, 64, 257, 1, True),
    (1, 32, 257, 64, 0, 2, True),
    (1, 128, 8192, 64, 65536, 1, True),
    (1, 128, 32768, 64, 65536, 1, True),
    (1, 128, 65536, 32, 65536, 1, True),
    (1, 31, 129, 4, 17, 2, False),
):
    q = torch.randn(batch, rows, heads, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn(batch, keys, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    w = torch.randn(batch, rows, heads, device="cuda", dtype=torch.bfloat16) * 0.1
    if qat:
        fp4_act_quant(q, 32, True)
        fp4_act_quant(k, 32, True)
    lengths = (
        torch.arange(first + 1, first + rows + 1, device="cuda").reshape(1, -1, 1)
        // ratio
    )
    positions = torch.arange(keys, device="cuda")

    def reference():
        with vendor_math():
            score = torch.einsum("bshd,btd->bsht", q, k)
        score = (score.relu_() * w.unsqueeze(-1)).sum(2)
        return score.masked_fill_(positions >= lengths, -torch.inf)

    def candidate():
        return backend(q, k, w, first=first, ratio=ratio)

    with torch.inference_mode():
        expected = reference()
        actual = candidate()
        assert torch.equal(torch.isneginf(expected), torch.isneginf(actual))
        finite = torch.isfinite(expected)
        error = expected[finite].float() - actual[finite].float()
        record = dict(
            batch=batch,
            rows=rows,
            keys=keys,
            heads=heads,
            first=first,
            ratio=ratio,
            fp4_qat=qat,
            exact_values=int((expected == actual).sum()),
            values=expected.numel(),
            finite_nmse=float(
                error.square().sum()
                / expected[finite].float().square().sum().clamp_min(1e-30)
            ),
            max_abs_error=float(error.abs().max()),
            head_intermediate_bytes=batch * rows * heads * keys * 2,
            fused_output_bytes=batch * rows * keys * 2,
        )
        selected_expected = (
            expected.topk(min(512, keys), dim=-1, sorted=False).indices.sort(-1).values
        )
        selected_actual = (
            actual.topk(min(512, keys), dim=-1, sorted=False).indices.sort(-1).values
        )
        selected_expected = torch.where(
            selected_expected < lengths, selected_expected, -1
        )
        selected_actual = torch.where(selected_actual < lengths, selected_actual, -1)
        record["selected_ids_exact"] = bool(
            torch.equal(selected_expected, selected_actual)
        )
        record["different_selected_slots"] = int(
            (selected_expected != selected_actual).sum()
        )
        timings = {}
        for name, fn in (("reference", reference), ("fused", candidate)):
            fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            durations = []
            for _ in range(3):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                value = fn()
                end.record()
                end.synchronize()
                durations.append(start.elapsed_time(end))
                del value
            timings[name] = dict(
                min_gpu_ms=min(durations),
                extra_peak_bytes=torch.cuda.max_memory_allocated() - before,
            )
        record["timings"] = timings
        records.append(record)
        print(json.dumps(record), flush=True)
        assert record["finite_nmse"] < 1e-5
        assert torch.equal(candidate(), actual)
    del q, k, w, expected, actual, lengths, positions, error
Path("records/fused-indexer-score.json").write_text(
    json.dumps(
        dict(status="pass", scope=__doc__, cases=records, backend=backend.stats()),
        indent=2,
    )
    + "\n"
)
