"""Actual model routes: successful forward, rollback, reset/release/close cleanup."""

import argparse
import json
import torch
from ds41_model import TargetRuntime
from ds41_routes import RouteJournal
from ds41_retention import RequestRetention
from ds41_samples import SampleBank

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--samples", action="store_true")
p.add_argument("--retention", action="store_true")
p.add_argument("--pending", type=int, default=8192)
a = p.parse_args()
journal = RouteJournal(max_pending=a.pending)
policy = RequestRetention() if a.retention else None
bank = SampleBank(budget_bytes=16 << 20, sample_every=1) if a.samples else None
r = TargetRuntime(
    a.catalog,
    max_context=128,
    expert_budget=24 << 30,
    route_journal=journal,
    retention_policy=policy,
    sample_bank=bank,
)
try:
    assert (
        journal.stats()["source_identity"] == r.checkpoint.metadata["source_identity"]
    )
    prompt = torch.tensor(
        [r.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    known, _, _ = r.forward(prompt)
    if policy is not None:
        assert policy.requests and r.pool.stats()["preferred_versions"] > 0
        original = dict(policy.requests)
        try:
            r.release_context(0)
            raise AssertionError("default context release accepted")
        except ValueError:
            pass
        assert policy.requests == original
    baseline = journal.stats()["committed"]
    assert journal.stats()["accepted_route_rows"] == prompt.shape[1] * r.args.n_layers
    assert baseline == min(prompt.shape[1], journal.staging_per_layer) * r.args.n_layers
    assert all(
        count == min(prompt.shape[1], journal.staging_per_layer)
        for count in journal.stats()["retained_by_layer"]
    )
    if bank is not None:
        bank.clear()
    handle = r.begin_transaction()
    r.forward(known.reshape(1, 1), r.position)
    assert journal.stats()["committed"] == baseline
    if bank is not None:
        assert bank.stats()["retained"] == 0
        assert r.sample_transactions.stats()["charged_bytes"] > 0
    assert journal.stats()["pending"] == r.args.n_layers
    r.rollback_transaction(handle)
    r.commit_transaction(handle)
    assert journal.stats()["committed"] == baseline and journal.stats()["pending"] == 0
    if bank is not None:
        assert bank.stats()["retained"] == 0
        assert r.sample_transactions.stats()["charged_bytes"] == 0
        handle = r.begin_transaction()
        r.forward(known.reshape(1, 1), r.position)
        assert bank.stats()["retained"] == 0
        r.commit_transaction(handle)
        assert bank.stats()["retained"] > 0
        assert r.sample_transactions.stats()["reserved_bytes"] == 0
    handle = r.begin_transaction()
    r.forward(known.reshape(1, 1), r.position)
    r.reset()
    if policy is not None:
        assert not policy.requests and r.pool.stats()["preferred_versions"] == 0
    assert journal.stats()["pending"] == 0 and journal.stats()["transactions"] == 0
    key = r.create_context()
    r.activate_context(key)
    token, _, _ = r.forward(prompt)
    handle = r.begin_transaction()
    r.forward(token.reshape(1, 1), r.position)
    r.activate_context(0)
    r.release_context(key)
    if policy is not None:
        assert not policy.requests
    assert journal.stats()["pending"] == 0 and journal.stats()["transactions"] == 0
    if bank is not None:
        assert r.sample_transactions.stats()["reserved_bytes"] == 0
    assert len({row["request_hash"] for row in journal.snapshot()}) == 2
    if bank is not None:
        bank.clear()
        before_failure = journal.stats()["committed"]
        original_head = r.model.head.forward

        def failed_head(*args, **kwargs):
            assert bank.stats()["retained"] == 0
            assert r.sample_transactions.stats()["charged_bytes"] > 0
            raise RuntimeError("injected ordinary-forward failure")

        r.model.head.forward = failed_head
        try:
            r.forward(prompt)
            raise AssertionError("injected failure was not raised")
        except RuntimeError as exc:
            assert "injected ordinary-forward failure" in str(exc)
        finally:
            r.model.head.forward = original_head
        assert bank.stats()["retained"] == 0
        assert r.sample_transactions.stats()["reserved_bytes"] == 0
        assert journal.stats()["committed"] == before_failure
        r.reset()
    r.begin_transaction()
    r.close()
    if policy is not None:
        assert not policy.requests
    assert journal.stats()["pending"] == 0 and journal.stats()["transactions"] == 0
    assert journal.stats()["dropped"] == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                retention_enabled=a.retention,
                sample_transactions=(
                    r.sample_transactions.stats() if bank is not None else None
                ),
                routes=journal.stats(),
                rollback_reset_release_close=True,
                independent_request_identities=True,
                scope="Real short target route integration, not locality/performance or sample capture qualification",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    r.close()
