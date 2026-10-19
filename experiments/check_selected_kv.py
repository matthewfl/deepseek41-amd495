"""Exact selected-bank attention checks: batches, strides, masks and fallback."""

import json
from pathlib import Path
import torch
from ds41_attention_banks import GatheredKVAttention
from ds41_attention_kernel import sparse_attn

torch.set_num_threads(32)
torch.manual_seed(4951017)
path = Path("records/selected-kv-correctness.json")
report = dict(status="running", scope=__doc__, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode():
        gather = GatheredKVAttention()
        limited = GatheredKVAttention(workspace_bytes=1)
        for b, s, n, k in ((2, 3, 1024, 640), (1, 1, 1024, 17), (1, 1, 0, 128)):
            # Noncontiguous sliced source banks, query and index tensors.
            window = torch.randn(b, 129, 512, device="cuda", dtype=torch.bfloat16)[
                :, :128
            ]
            compressed = torch.randn(
                b, n + 1, 512, device="cuda", dtype=torch.bfloat16
            )[:, :n]
            q = torch.empty(
                b, s, 64, 1024, device="cuda", dtype=torch.bfloat16
            ).normal_(0, 0.1)[..., ::2]
            assert not q.is_contiguous()
            ids = torch.randint(
                0, 128 + n, (b, s, k * 2), device="cuda", dtype=torch.int32
            )[..., ::2]
            ids[..., ::7] = -1
            sink = torch.zeros(64, device="cuda", dtype=torch.float32)
            original_window, original_compressed = window.clone(), compressed.clone()

            def reference():
                return sparse_attn(
                    q.contiguous(),
                    torch.cat((window, compressed), dim=1),
                    sink,
                    ids.contiguous(),
                    512**-0.5,
                )

            expected = reference()
            actual = gather(q, window, compressed, sink, ids, 512**-0.5)
            assert torch.equal(actual, expected), (b, s, n, k, "gather mismatch")
            assert torch.equal(
                limited(q, window, compressed, sink, ids, 512**-0.5), expected
            )
            q.neg_()
            assert torch.equal(
                gather(q, window, compressed, sink, ids, 512**-0.5), reference()
            )
            assert torch.equal(window, original_window) and torch.equal(
                compressed, original_compressed
            )
            report["cases"].append(
                dict(
                    batch=b,
                    queries=s,
                    compressed_rows=n,
                    selected=k,
                    exact=True,
                    workspace_fallback_exact=True,
                    changed_input_exact=True,
                    source_unchanged=True,
                )
            )
            save()
        assert gather.stats()["calls"] == 4 and gather.stats()["fallbacks"] == 2
        assert limited.stats()["calls"] == 0 and limited.stats()["fallbacks"] == 3
        report.update(
            status="component_pass", gather=gather.stats(), limited=limited.stats()
        )
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
