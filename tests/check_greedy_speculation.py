"""Released target greedy verification: accepted and rejected proposals, EOS/budget."""

import argparse
import json
import torch
from ds41_model import TargetRuntime
from ds41_routes import RouteJournal
from ds41_samples import SampleBank
from ds41_speculation import verify_greedy, verify_batched_greedy

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--batched", action="store_true")
p.add_argument("--samples", action="store_true")
p.add_argument("--routes", action="store_true")
a = p.parse_args()
verify = verify_batched_greedy if a.batched else verify_greedy
routes = RouteJournal(max_pending=8192) if a.routes else None
bank = SampleBank(budget_bytes=16 << 20, sample_every=1) if a.samples else None
r = TargetRuntime(
    a.catalog,
    max_context=128,
    expert_budget=32 << 30,
    mtp=True,
    route_journal=routes,
    sample_bank=bank,
)
try:
    prompt = torch.tensor(
        [r.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    known, _, features = r.forward(prompt)
    r.seed_draft(features)
    before_routes = None if routes is None else routes.stats()["committed"]
    checkpoint = r.begin_transaction()
    # Teacher-forced greedy continuation is the oracle for all following paths.
    current = known
    expected = []
    for _ in range(5):
        position = r.position
        current, _, hidden = r.forward(current.reshape(1, 1), position)
        r.seed_draft(hidden, position)
        expected.append(int(current.item()))
    r.rollback_transaction(checkpoint)
    r.commit_transaction(checkpoint)
    if routes is not None:
        assert routes.stats()["committed"] == before_routes
        assert routes.stats()["pending"] == 0
    # Each independent test starts at the exact same main/draft state.
    cases = []
    for mismatch, budget, eos in (
        (None, 5, -1),
        (0, 5, -1),
        (2, 5, -1),
        (None, 2, -1),
        (None, 5, expected[1]),
    ):
        proposals = torch.tensor([[int(known.item()), *expected]], device="cuda")
        if mismatch is not None:
            proposals[0, mismatch + 1] = (
                proposals[0, mismatch + 1] + 1
            ) % r.args.vocab_size
        if bank is not None:
            bank.clear()
        start = r.position
        result = verify(
            r, known, features[:, -1:], proposals, max_tokens=budget, eos_id=eos
        )
        count = min(budget, 5 if mismatch is None else mismatch + 1)
        if eos in expected[:count]:
            count = expected.index(eos) + 1
        assert result.tokens == tuple(expected[:count])
        limit = min(budget, 5)
        assert result.target_steps == (
            limit + (count if count < limit else 0) if a.batched else count
        )
        assert result.accepted_draft == count - int(
            mismatch is not None and mismatch < count
        )
        if bank is not None:
            samples = tuple(bank.slots.values())
            assert samples, "accepted verification published no samples"
            assert all(start <= s.position < start + count for s in samples)
            assert r.sample_transactions.stats()["reserved_bytes"] == 0
        assert r.position == prompt.shape[1] + count
        assert r._contexts.contexts[r._contexts.active].draft_position == r.position
        assert result.stopped == (expected[count - 1] == eos)
        assert r._contexts.stats()["checkpoints"] == 0
        cases.append(
            dict(
                mismatch=mismatch,
                budget=budget,
                eos=eos,
                tokens=result.tokens,
                accepted=result.accepted_draft,
            )
        )
        r.reset()
        replay, _, features = r.forward(prompt)
        assert torch.equal(replay, known)
        r.seed_draft(features)
    buffers = [
        value.clone() for value in r._contexts.contexts[r._contexts.active].buffers
    ]
    old_position = r.position
    original_seed = r.seed_draft

    def failing_seed(*args, **kwargs):
        original_seed(*args, **kwargs)
        raise RuntimeError("injected error after draft KV mutation")

    r.seed_draft = failing_seed
    if bank is not None:
        bank.clear()
    try:
        verify(r, known, features[:, -1:], proposals, max_tokens=1, eos_id=-1)
    except RuntimeError as error:
        assert "injected error" in str(error)
    else:
        raise AssertionError("expected verification failure")
    finally:
        r.seed_draft = original_seed
    if bank is not None:
        assert bank.stats()["retained"] == 0
        assert r.sample_transactions.stats()["reserved_bytes"] == 0
    assert r.position == old_position
    assert all(
        torch.equal(old, current)
        for old, current in zip(
            buffers, r._contexts.contexts[r._contexts.active].buffers
        )
    )
    assert r._contexts.stats()["checkpoints"] == 0
    assert not r._failed
    native_proposals, _, _ = r.draft(known, features[:, -1:].contiguous())
    native = verify(
        r, known, features[:, -1:], native_proposals, max_tokens=5, eos_id=-1
    )
    assert native.tokens == tuple(expected[: len(native.tokens)])
    if routes is not None:
        assert routes.stats()["pending"] == 0 and routes.stats()["transactions"] == 0
        assert routes.stats()["dropped"] == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                routes=None if routes is None else routes.stats(),
                batched=a.batched,
                sample_transactions=(
                    r.sample_transactions.stats() if bank is not None else None
                ),
                rejected_sample_positions_excluded=bool(bank is not None),
                injected_failure_restores_all_request_buffers=True,
                native_draft_tokens=native_proposals.cpu().tolist(),
                native_accepted=native.accepted_draft,
                native_verified_tokens=native.tokens,
                cases=cases,
                scope="Released target verification and rejection replay; not accepted-output throughput or global quality certification",
            ),
            indent=2,
        )
    )
finally:
    r.close()
