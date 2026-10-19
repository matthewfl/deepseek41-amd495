"""Real checkpoint: interleaved requests must match isolated reference logits."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=64, expert_budget=32 << 30)
try:
    deadline = time.monotonic() + 600
    prompts = ["The capital of France is", "The capital of Japan is"]
    inputs = [
        torch.tensor(
            [runtime.tokenizer.encode(s, add_special_tokens=True)], device="cuda"
        )
        for s in prompts
    ]
    reference = []
    for ids in inputs:
        runtime.reset()
        values = []
        for step in range(2):
            assert time.monotonic() < deadline
            token, logits, _ = runtime.forward(
                ids if step == 0 else token.reshape(1, 1),
                0 if step == 0 else ids.shape[1],
            )
            values.append((token.clone(), logits.cpu()))
        reference.append(values)
    runtime.reset()
    keys = [runtime.create_context(), runtime.create_context()]
    tokens = {}
    exact = 0
    for step in range(2):
        for index, key in enumerate(keys):
            assert time.monotonic() < deadline
            runtime.activate_context(key)
            ids = inputs[index]
            token, logits, _ = runtime.forward(
                ids if step == 0 else tokens[key].reshape(1, 1),
                0 if step == 0 else ids.shape[1],
            )
            assert torch.equal(logits.cpu(), reference[index][step][1]), (index, step)
            assert torch.equal(token, reference[index][step][0])
            tokens[key] = token
            exact += logits.numel()
    runtime.activate_context(0)
    for key in keys:
        runtime.release_context(key)
    assert runtime.position == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                prompts=prompts,
                interleaved_requests=2,
                exact_logit_values=exact,
                bytes_per_context=runtime._contexts.bytes_per_context,
                remaining_contexts=len(runtime._contexts.contexts),
                scope="Serialized shared-model interleaving with independent KV/history; not concurrent batching, MTP or HTTP acceptance",
            ),
            indent=2,
        )
    )
finally:
    runtime.close()
