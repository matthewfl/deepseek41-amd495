"""Released target reset/replay and actual unload, using a short prompt."""

import argparse
import json
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=64, expert_budget=8 << 30)
try:
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    first, logits, _ = runtime.forward(ids)
    token = int(first.item())
    first_logits = logits.cpu()
    try:
        runtime.forward(ids, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("reused KV context without reset")
    runtime.reset()
    replay, replayed, _ = runtime.forward(ids)
    assert int(replay.item()) == token
    assert torch.equal(replayed.cpu(), first_logits)
    runtime.reset()
    assert runtime.position == 0
    before = torch.cuda.memory_allocated()
    runtime.close()
    after = torch.cuda.memory_allocated()
    assert before - after >= runtime.dense_bytes
    try:
        runtime.forward(ids)
    except RuntimeError:
        pass
    else:
        raise AssertionError("closed target accepted work")
    print(
        json.dumps(
            {
                "status": "PASS",
                "source_identity": runtime.checkpoint.metadata["source_identity"],
                "prompt": "The capital of France is",
                "first_token": token,
                "decoded_first_token": runtime.tokenizer.decode([token]),
                "reset_replay_logits_exact": True,
                "discontinuous_context_rejected": True,
                "closed_runtime_rejected": True,
                "dense_native_payload_bytes": runtime.dense_bytes,
                "torch_active_bytes_released_on_close": before - after,
                "scope": "Released full text target reset/replay and unload at short context; no teacher-quality/MTP/mixed-tier/concurrent-serving or TPS acceptance",
            },
            indent=2,
        )
    )
finally:
    runtime.close()
