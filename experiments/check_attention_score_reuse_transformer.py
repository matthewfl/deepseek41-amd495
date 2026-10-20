"""Small random Transformer, real attention geometry; no source weights/quality/TPS."""

import argparse
import json
from pathlib import Path
import torch
from small_mtp_fixture import make_runtime
from ds41_attention import FusedSparseAttention
from ds41_speculation import verify_batched_greedy

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    torch.set_num_threads(32)
    torch.set_default_device("cuda")
    torch.manual_seed(4951017)
    with torch.inference_mode():
        r = make_runtime(
            "/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017",
            wide_attention=True,
        )
        r.fused_attention = FusedSparseAttention()
        for layer in r.model.layers:
            layer.attn.sparse_attention = r.fused_attention
        prompt = torch.randint(0, 128, (1, 512))
        expected = None
        for enabled in (False, True):
            r.reset()
            r.set_attention_score_reuse(enabled)
            before = r.fused_attention.score_reuse_calls
            token, logits, hidden = r.forward(prompt)
            r.seed_draft(hidden)
            prefix = [logits.clone(), hidden.clone()]
            draft = tuple(
                v.clone() for v in r.draft(token, hidden[:, -1:].contiguous())
            )
            states = [
                v.clone() for v in r._contexts.contexts[r._contexts.active].buffers
            ]
            rows = []
            for _ in range(3):
                pos = r.position
                token, score, feature = r.forward(token.reshape(1, 1), pos)
                r.seed_draft(feature, pos)
                rows.extend([token.clone(), score.clone(), feature.clone()])
            proposals, _, _ = r.draft(token, feature[:, -1:].contiguous())
            block = verify_batched_greedy(
                r,
                token,
                feature[:, -1:].contiguous(),
                proposals,
                max_tokens=3,
                eos_id=129,
            )
            rows.extend(
                [
                    torch.tensor(block.tokens),
                    block.last_hidden.clone(),
                    torch.tensor(
                        [
                            r.position,
                            r._contexts.contexts[r._contexts.active].draft_position,
                            block.accepted_draft,
                        ]
                    ),
                ]
            )
            end_states = [
                v.clone() for v in r._contexts.contexts[r._contexts.active].buffers
            ]
            result = prefix + list(draft) + states + rows + end_states
            if expected is None:
                expected = [v.clone() for v in result]
            assert all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(result, expected)
            ), "prefix/draft/cache/decode replay"
            used = r.fused_attention.score_reuse_calls - before
            assert used == (3 if enabled else 0), used
            report["cases"].append(
                dict(
                    enabled=enabled,
                    score_reuse_calls=used,
                    prefix_draft_cache_decode_exact=True,
                    mtp_transaction_and_final_cache_exact=True,
                    accepted_draft=block.accepted_draft,
                )
            )
            save()
        report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
