"""Released target chunk vs sequential verification, including state and timing."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--vendor-prefill", action="store_true")
a = p.parse_args()
r = TargetRuntime(
    a.catalog,
    max_context=128,
    expert_budget=64 << 30,
    mtp=True,
    deterministic_math=a.vendor_prefill,
    dense_vendor_budget=(1 << 30) if a.vendor_prefill else 0,
)
try:
    prompt = torch.tensor(
        [r.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    known, _, features = r.forward(prompt)
    prefill_builds = (
        None if r.dense_vendor is None else r.dense_vendor.stats()["builds"]
    )
    r.seed_draft(features)
    proposals, _, _ = r.draft(known, features[:, -1:].contiguous())
    inputs = proposals[:, :5].contiguous()
    transaction = r.begin_transaction()
    expected, expected_hidden = [], []
    for index in range(5):
        position = r.position
        _, logits, hidden = r.forward(inputs[:, index : index + 1], position)
        r.seed_draft(hidden, position)
        expected.append(logits)
        expected_hidden.append(hidden)
    expected = torch.stack(expected, dim=1)
    expected_hidden = torch.cat(expected_hidden, dim=1)
    buffers = [
        value.clone() for value in r._contexts.contexts[r._contexts.active].buffers
    ]
    r.rollback_transaction(transaction)
    # Warm sequential comparison has no timed source loads.
    loads = r.pool.stats()["loads"]
    torch.cuda.synchronize()
    started = time.monotonic()
    for index in range(5):
        position = r.position
        _, _, hidden = r.forward(inputs[:, index : index + 1], position)
        r.seed_draft(hidden, position)
    torch.cuda.synchronize()
    sequential_seconds = time.monotonic() - started
    r.rollback_transaction(transaction)
    torch.cuda.synchronize()
    started = time.monotonic()
    _, actual, hidden = r.forward(inputs, r.position, full_logits=True)
    r.seed_draft(hidden, prompt.shape[1])
    torch.cuda.synchronize()
    chunk_seconds = time.monotonic() - started
    timed_loads = r.pool.stats()["loads"] - loads
    nmse = float(
        (actual - expected).square().sum() / expected.square().sum().clamp_min(1e-30)
    )
    changed = []
    for index, (before, after) in enumerate(
        zip(buffers, r._contexts.contexts[r._contexts.active].buffers)
    ):
        if not torch.equal(before.view(torch.uint8), after.view(torch.uint8)):
            changed.append(index)
    exact = torch.equal(actual, expected)
    argmax = torch.equal(actual.argmax(-1), expected.argmax(-1))
    result = dict(
        status=(
            "PASS"
            if exact and not changed and torch.equal(hidden, expected_hidden)
            else "DIFF"
        ),
        logits_exact=exact,
        argmax_exact=argmax,
        logit_nmse=nmse,
        max_abs_logit_error=float((actual - expected).abs().max()),
        hidden_exact=torch.equal(hidden, expected_hidden),
        changed_buffer_indices=changed,
        sequential_seconds=sequential_seconds,
        chunk_seconds=chunk_seconds,
        verified_positions=5,
        timed_expert_loads=timed_loads,
        scope="Five target input positions, not accepted-output TPS or long-context qualification",
        vendor_prefill=a.vendor_prefill,
        dense_vendor=None if r.dense_vendor is None else r.dense_vendor.stats(),
    )
    if r.dense_vendor is not None:
        assert r.dense_vendor.stats()["builds"] == prefill_builds
        assert not r.dense_vendor.active
    print(json.dumps(result, indent=2), flush=True)
    r.rollback_transaction(transaction)
    r.commit_transaction(transaction)
    assert result["status"] == "PASS", result
finally:
    r.close()
