"""Real target state rollback after rejected branches and injected failure."""

import argparse
import json
import torch
from ds41_model import TargetRuntime
from ds41_samples import SampleBank

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
bank = SampleBank(budget_bytes=2 << 20, sample_every=1)
runtime = TargetRuntime(
    a.catalog, max_context=64, expert_budget=32 << 30, sample_bank=bank
)


def rejects(call, kind):
    try:
        call()
    except kind:
        return
    raise AssertionError("invalid transaction operation accepted")


try:
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    token, _, _ = runtime.forward(ids)
    prefix = runtime.position
    paris = token.reshape(1, 1)
    period, first, _ = runtime.forward(paris, prefix)
    reference_first = first.cpu()
    _, second, _ = runtime.forward(period.reshape(1, 1), prefix + 1)
    reference_second = second.cpu()
    extra = torch.tensor(
        [[runtime.tokenizer.encode(" It", add_special_tokens=False)[0]]], device="cuda"
    )
    _, after, _ = runtime.forward(extra, prefix + 2)
    reference_after = after.cpu()
    runtime.reset()
    runtime.forward(ids)
    request_id = runtime._contexts.contexts[0].request_id
    before_samples = bank.stats()["observations"]
    transaction = runtime.begin_transaction()
    assert runtime._contexts.stats()["checkpoints"] == 1
    rejects(runtime.begin_transaction, RuntimeError)
    other = runtime.create_context()
    runtime.activate_context(other)
    rejects(lambda: runtime.rollback_transaction(transaction), ValueError)
    runtime.activate_context(0)
    runtime.release_context(other)
    # Real speculative work mutates history, compressor partial groups and KV.
    wrong = torch.tensor(
        [[runtime.tokenizer.encode(" London", add_special_tokens=False)[0]]],
        device="cuda",
    )
    runtime.forward(wrong, prefix, transaction=transaction)
    runtime.rollback_transaction(transaction)
    assert runtime.position == prefix and not runtime._failed
    assert runtime._contexts.contexts[0].request_id == request_id
    # A partial failed operation is recoverable from the same transaction.

    def fail(*args, **kwargs):
        runtime._contexts.contexts[0].buffers[0].fill_(123)
        raise RuntimeError("injected provisional failure")

    runtime.model.forward = fail
    rejects(lambda: runtime.forward(paris, prefix), RuntimeError)
    assert runtime._failed
    rejects(lambda: runtime.commit_transaction(transaction), RuntimeError)
    del runtime.model.forward
    runtime.rollback_transaction(transaction)
    replay, score, _ = runtime.forward(paris, prefix)
    assert torch.equal(score.cpu(), reference_first)
    _, score, _ = runtime.forward(replay.reshape(1, 1), prefix + 1)
    assert torch.equal(score.cpu(), reference_second)
    assert bank.stats()["observations"] == before_samples, "provisional samples escaped"
    before = torch.cuda.memory_allocated()
    runtime.commit_transaction(transaction)
    released = before - torch.cuda.memory_allocated()
    assert released >= runtime._contexts.bytes_per_context
    assert runtime._contexts.stats()["checkpoints"] == 0
    _, score, _ = runtime.forward(extra, prefix + 2)
    assert torch.equal(score.cpu(), reference_after)
    assert bank.stats()["observations"] > before_samples
    rejects(lambda: runtime.rollback_transaction(transaction), ValueError)
    # Zero-position transactions also prevent execution-mode changes. Reset
    # invalidates their saved state without leaving a checkpoint allocation.
    runtime.reset()
    saved = runtime.begin_transaction()
    rejects(lambda: runtime.set_native_linear_kernel("fp8_tiled"), RuntimeError)
    rejects(lambda: runtime.set_compiled_math(False), RuntimeError)
    runtime.reset()
    rejects(lambda: runtime.rollback_transaction(saved), ValueError)
    other = runtime.create_context()
    runtime.activate_context(other)
    runtime.begin_transaction()
    runtime.activate_context(0)
    runtime.release_context(other)
    assert not runtime._transactions and not runtime._contexts.saved
    print(
        json.dumps(
            dict(
                status="PASS",
                source_identity=runtime.checkpoint.metadata["source_identity"],
                prefix_tokens=prefix,
                request_payload_bytes=runtime._contexts.bytes_per_context,
                three_reference_logit_vectors_exact=True,
                wrong_branch_rollback=True,
                partial_failure_rollback=True,
                provisional_sampling_suppressed=True,
                post_commit_sampling_resumed=True,
                checkpoint_active_bytes_released=released,
                mode_change_while_saved_rejected=True,
                reset_and_release_invalidated_transactions=True,
                final_state_stats=runtime._contexts.stats(),
                scope="Real main-target transaction state recovery at short context and ratio-2 group boundary; no draft model, MTP verification/sampling or TPS acceptance",
            ),
            indent=2,
        )
    )
finally:
    runtime.close()
