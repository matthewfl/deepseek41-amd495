"""Fixed compressor random model: target/draft, greedy verifiers and cache transactions.

No released weights, adaptive expert pool, disk pressure, model quality or TPS.
"""

import argparse
import json
from pathlib import Path
import time
import torch
from ds41_speculation import verify_greedy, verify_batched_greedy
from small_mtp_fixture import make_runtime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--checkpoint",
    type=Path,
    default=Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017"),
)
p.add_argument("--report", type=Path, default=Path("records/fixed-compressor-mtp.json"))
a = p.parse_args()
report = dict(
    status="running",
    scope=__doc__,
    cases=[],
    proposal_scope="Acceptance/rejection cases use constructed oracle drafts; not a measured trained-model acceptance rate.",
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    started = time.monotonic()
    torch.set_num_threads(32)
    torch.set_default_device("cuda")
    torch.manual_seed(4951017)
    with torch.inference_mode():
        r = make_runtime(a.checkpoint, compressor_ratio=2)
        r.set_compressor_projection(True)
        report["geometry"] = dict(
            compressor_mode="fixed_bf16_origin_f32_output",
            target_layers=3,
            draft_layers=1,
            dim=128,
            hc_mult=2,
            attention_heads=4,
            head_dim=32,
            index_heads=4,
            index_head_dim=128,
            prefix=24,
            max_context=96,
        )
        prompt = torch.randint(0, 128, (1, 24))
        known, _, hidden = r.forward(prompt)
        r.seed_draft(hidden)
        last = hidden[:, -1:].contiguous()
        draft_reference = tuple(value.clone() for value in r.draft(known, last))
        transaction = r.begin_transaction()
        current = known
        inputs, logits, features, greedy = [], [], [], []
        for _ in range(5):
            inputs.append(current.reshape(1, 1))
            pos = r.position
            current, scores, row = r.forward(current.reshape(1, 1), pos)
            r.seed_draft(row, pos)
            logits.append(scores)
            features.append(row)
            greedy.append(int(current.item()))
        expected_logits = torch.stack(logits, dim=1)
        expected_features = torch.cat(features, dim=1)
        expected_buffers = [v.clone() for v in r._contexts.contexts[0].buffers]
        r.rollback_transaction(transaction)
        _, actual_logits, actual_features = r.forward(
            torch.cat(inputs, dim=1), r.position, full_logits=True
        )
        r.seed_draft(actual_features, 24)
        assert torch.equal(actual_logits, expected_logits), "chunk logits"
        assert torch.equal(actual_features, expected_features), "chunk target features"
        assert all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(expected_buffers, r._contexts.contexts[0].buffers)
        ), "chunk/draft buffers"
        r.rollback_transaction(transaction)
        r.commit_transaction(transaction)
        assert all(
            torch.equal(x, y) for x, y in zip(draft_reference, r.draft(known, last))
        ), "draft after rollback"
        report["chunk_logits_features_caches_and_draft_exact"] = True
        assert r.compressor_projection.calls > 0
        report["compressor_identity"] = r.pool.ops.compressor_projection_identity
        base = r._contexts.save(r.precision_manifest.snapshot())

        def restore(handle=base):
            r._contexts.restore(handle)
            context = r._contexts.contexts[r._contexts.active]
            r.position, r._failed = context.position, context.failed
            r.last_precision_epoch = context.last_precision_epoch
            r.helpers.shared_attn = r.helpers.SharedAttentionRuntime()

        proposals = torch.tensor([[int(known.item()), *greedy]], dtype=torch.int64)
        for mode in (
            "all_match",
            "reject_first",
            "reject_third",
            "limited_two",
            "eos_first",
        ):
            candidate = proposals.clone()
            if mode in ("reject_first", "reject_third"):
                index = 1 if mode == "reject_first" else 3
                candidate[0, index] = (int(candidate[0, index]) + 1) % 128
            limit = 2 if mode == "limited_two" else 5
            eos = greedy[0] if mode == "eos_first" else 129
            restore()
            expected = verify_greedy(
                r, known, last, candidate, max_tokens=limit, eos_id=eos
            )
            reference_buffers = [v.clone() for v in r._contexts.contexts[0].buffers]
            reference_position = (r.position, r._contexts.contexts[0].draft_position)
            restore()
            actual = verify_batched_greedy(
                r, known, last, candidate, max_tokens=limit, eos_id=eos
            )
            assert (
                actual.tokens == expected.tokens
                and actual.accepted_draft == expected.accepted_draft
                and actual.stopped == expected.stopped
            ), mode
            assert torch.equal(actual.last_hidden, expected.last_hidden), (
                mode,
                "last features",
            )
            assert reference_position == (
                r.position,
                r._contexts.contexts[0].draft_position,
            ), mode
            assert all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(reference_buffers, r._contexts.contexts[0].buffers)
            ), (mode, "buffers")
            assert not r._transactions and not hasattr(r.helpers, "_ds41_chunk_states")
            report["cases"].append(
                dict(
                    mode=mode,
                    tokens=list(actual.tokens),
                    accepted=actual.accepted_draft,
                    target_steps=actual.target_steps,
                    exact=True,
                    position=r.position,
                    draft_position=r._contexts.contexts[0].draft_position,
                )
            )
            save()
        restore()
        before_failure = [v.clone() for v in r._contexts.contexts[0].buffers]
        scorer = r.model.layers[1].attn.base.indexer.forward
        original = scorer._queries

        def fail_after_index(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected after ratio2 index/partial compressor writes")

        scorer._queries = fail_after_index
        try:
            verify_batched_greedy(r, known, last, proposals, max_tokens=5, eos_id=129)
            raise AssertionError("injected failure did not run")
        except RuntimeError as error:
            assert (
                str(error) == "injected after ratio2 index/partial compressor writes"
            ), error
        finally:
            scorer._queries = original
        assert (
            r.position == 24
            and r._contexts.contexts[0].draft_position == 24
            and not r._failed
        )
        assert all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(before_failure, r._contexts.contexts[0].buffers)
        )
        assert not r._transactions and not hasattr(r.helpers, "_ds41_chunk_states")
        assert all(
            torch.equal(x, y) for x, y in zip(draft_reference, r.draft(known, last))
        )
        report["injected_failure_restores_target_draft_and_request"] = True
        other = r.create_context()
        r.activate_context(other)
        other_known, _, other_features = r.forward(prompt.flip(-1))
        r.seed_draft(other_features)
        other_last = other_features[:, -1:].contiguous()
        other_draft = r.draft(other_known, other_last)[0]
        other_base = r._contexts.save(r.precision_manifest.snapshot())
        other_reference = verify_greedy(
            r, other_known, other_last, other_draft, max_tokens=5, eos_id=129
        )
        other_reference_buffers = [
            value.clone() for value in r._contexts.contexts[other].buffers
        ]
        restore(other_base)
        other_before = [value.clone() for value in r._contexts.contexts[other].buffers]
        r.activate_context(0)
        restore()
        verify_batched_greedy(r, known, last, proposals, max_tokens=5, eos_id=129)
        assert all(
            torch.equal(left.view(torch.uint8), right.view(torch.uint8))
            for left, right in zip(other_before, r._contexts.contexts[other].buffers)
        ), "inactive request changed"
        first_before = [value.clone() for value in r._contexts.contexts[0].buffers]
        first_position = (r.position, r._contexts.contexts[0].draft_position)
        r.activate_context(other)
        other_actual = verify_batched_greedy(
            r, other_known, other_last, other_draft, max_tokens=5, eos_id=129
        )
        assert other_actual.tokens == other_reference.tokens
        assert other_actual.accepted_draft == other_reference.accepted_draft
        assert torch.equal(other_actual.last_hidden, other_reference.last_hidden)
        assert all(
            torch.equal(left.view(torch.uint8), right.view(torch.uint8))
            for left, right in zip(
                other_reference_buffers, r._contexts.contexts[other].buffers
            )
        ), "second request replay"
        assert all(
            torch.equal(left.view(torch.uint8), right.view(torch.uint8))
            for left, right in zip(first_before, r._contexts.contexts[0].buffers)
        ), "first request changed"
        r._contexts.discard(other_base)
        r.activate_context(0)
        assert first_position == (r.position, r._contexts.contexts[0].draft_position)
        r.release_context(other)
        report["interleaved_context_target_draft_and_cache_isolation"] = True
        report["chunk_index"] = [
            layer.attn.chunk_index.stats() for layer in r.model.layers
        ]
        assert (
            report["chunk_index"][0]["calls"] == 0
            and report["chunk_index"][1]["calls"] == 0
            and report["chunk_index"][0]["fallbacks"] > 0
            and report["chunk_index"][1]["fallbacks"] > 0
        )
        r._contexts.discard(base)
        report.update(
            status="component_pass",
            elapsed_seconds=time.monotonic() - started,
            state=r._contexts.stats(),
        )
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
