"""Released native DSpark loading, resident weights, seed and draft replay."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
started = time.monotonic()
runtime = TargetRuntime(a.catalog, max_context=128, expert_budget=32 << 30, mtp=True)
try:
    loaded = time.monotonic() - started
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    output, score, features = runtime.forward(ids)
    assert (
        features.shape == (1, ids.shape[1], 15360) and features.dtype == torch.bfloat16
    )
    runtime.seed_draft(features)
    transaction = runtime.begin_transaction()
    before = runtime.mtp_pool.stats()["loads"]
    start = time.monotonic()
    draft, logits, confidence = runtime.draft(output, features[:, -1:].contiguous())
    first = draft.cpu()
    first_logits = logits.cpu()
    first_confidence = confidence.cpu()
    elapsed = time.monotonic() - start
    assert (
        draft.shape == (1, 6)
        and logits.shape == (1, 5, 129280)
        and confidence.shape == (1, 5)
    )
    assert torch.isfinite(logits).all() and torch.isfinite(confidence).all()
    assert int(draft[0, 0]) == int(output.item())
    assert runtime.position == ids.shape[1]
    runtime.rollback_transaction(transaction)
    replay, replay_logits, replay_confidence = runtime.draft(
        output, features[:, -1:].contiguous()
    )
    assert torch.equal(replay.cpu(), first)
    assert torch.equal(replay_logits.cpu(), first_logits)
    assert torch.equal(replay_confidence.cpu(), first_confidence)
    runtime.commit_transaction(transaction)
    assert runtime.mtp_pool.stats()["loads"] == before
    print(
        json.dumps(
            dict(
                status="PASS",
                source_identity=runtime.checkpoint.metadata["source_identity"],
                target_first_token=int(output.item()),
                draft_token_ids=first.tolist(),
                draft_text=runtime.tokenizer.decode(first[0].tolist()),
                confidence=first_confidence.tolist(),
                draft_logits_finite=True,
                draft_replay_all_values_exact=True,
                target_position_unchanged=True,
                native_draft_stages=len(runtime.model.mtp),
                trained_block_size=runtime.args.dspark_block_size,
                resident_experts=len(runtime._mtp_pins),
                mtp_routed_bytes=runtime.mtp_routed_bytes,
                total_native_dense_bytes=runtime.dense_bytes,
                context_bytes=runtime._contexts.bytes_per_context,
                load_seconds=loaded,
                first_draft_seconds=elapsed,
                mtp_pool=runtime.mtp_pool.stats(),
                scope="Released native draft executes with source encodings and all MTP experts resident; replay correctness only, no accepted-output speedup, target verification or model-quality acceptance",
            ),
            indent=2,
        )
    )
finally:
    runtime.close()
