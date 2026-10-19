"""Released target actual-input collection with bit-exact sampling-off replay."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime
from ds41_samples import SampleBank

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
bank = SampleBank(budget_bytes=16 << 20, sample_every=1, per_stratum=8)
runtime = TargetRuntime(
    a.catalog, max_context=64, expert_budget=32 << 30, sample_bank=bank
)
try:
    prompts = ["The capital of France is", "The capital of Japan is"]
    requests = [
        next(str(i) for i in range(1000) if bank.request_identity(str(i))[1] == split)
        for split in ("training", "validation")
    ]
    references = []
    ids = []
    deadline = time.monotonic() + 600
    for prompt, request in zip(prompts, requests):
        assert time.monotonic() < deadline
        runtime.reset()
        runtime._contexts.contexts[0].request_id = request
        tokens = torch.tensor(
            [runtime.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
        )
        ids.append(tokens)
        token, score, _ = runtime.forward(tokens)
        references.append((int(token.item()), score.cpu()))
    stats = bank.stats()
    assert stats["training"] > 0 and stats["validation"] > 0
    assert stats["duplicates"] > 0
    assert stats["charged_bytes"] <= 16 << 20
    assert stats["errors"] == 0
    for key in {sample.expert for sample in bank.slots.values()}:
        training = bank.samples(key, "training")
        validation = bank.samples(key, "validation")
        assert not {s.request_hash for s in training} & {
            s.request_hash for s in validation
        }
        assert not {s.values for s in training} & {s.values for s in validation}
        assert all(
            len(s.values) == 10240 and s.width == 5120 and s.precision_epoch == 0
            for s in (*training, *validation)
        )
    runtime.sample_bank = None
    for tokens, (token, score) in zip(ids, references):
        assert time.monotonic() < deadline
        runtime.reset()
        replay, replayed, _ = runtime.forward(tokens)
        assert int(replay.item()) == token
        assert torch.equal(replayed.cpu(), score)
    before_clear = bank.stats()["charged_bytes"]
    bank.pause(clear=True)
    assert bank.stats()["charged_bytes"] == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                prompts=prompts,
                first_tokens=[v[0] for v in references],
                sample_stats=stats,
                retained_training_validation_request_sets_disjoint=True,
                retained_cross_split_input_bytes_disjoint=True,
                sampling_off_replay_logits_exact=True,
                logical_sample_bytes_released_on_clear=before_clear,
                scope="Real native input capture at all routed expert layers with deliberately dense diagnostic sampling; not calibrated quantization quality, RSS release, normal-rate overhead or TPS acceptance",
            ),
            indent=2,
        )
    )
finally:
    runtime.close()
