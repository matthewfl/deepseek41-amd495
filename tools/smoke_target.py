"""Short released-model correctness smoke, not a throughput benchmark."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--prompt", default="The capital of France is")
p.add_argument("--tokens", type=int, default=3)
p.add_argument("--expert-gib", type=int, default=8)
a = p.parse_args()
if a.tokens < 1:
    raise ValueError("tokens must be positive")
start = time.monotonic()
runtime = TargetRuntime(
    a.catalog,
    max_context=128,
    expert_budget=a.expert_gib << 30,
    progress=lambda text: print(text, flush=True),
)
loaded = time.monotonic()
print("LOAD_COMPLETE", loaded - start, flush=True)
try:
    ids = runtime.tokenizer.encode(a.prompt, add_special_tokens=True)
    tensor = torch.tensor([ids], dtype=torch.int64, device="cuda")
    generated = []
    for step in range(a.tokens):
        before = time.monotonic()
        output, logits, _ = runtime.forward(
            tensor, 0 if step == 0 else len(ids) + step - 1
        )
        assert torch.isfinite(logits).all()
        token = int(output.item())
        generated.append(token)
        print(
            json.dumps(
                {
                    "step": step,
                    "token": token,
                    "text": runtime.tokenizer.decode([token]),
                    "elapsed_s": time.monotonic() - before,
                    "pool": runtime.pool.stats(),
                }
            ),
            flush=True,
        )
        if token == runtime.tokenizer.eos_token_id:
            break
        tensor = output.reshape(1, 1)
    print(
        json.dumps(
            {
                "status": "PASS",
                "source_identity": runtime.checkpoint.metadata["source_identity"],
                "execution_mode": "eager reference correctness smoke",
                "expert_budget_bytes": a.expert_gib << 30,
                "mtp_enabled": False,
                "prompt": a.prompt,
                "input_tokens": len(ids),
                "generated_token_ids": generated,
                "generated_text": runtime.tokenizer.decode(generated),
                "dense_native_payload_bytes": runtime.dense_bytes,
                "loaded_tensor_count": runtime.loaded_tensors,
                "load_s": loaded - start,
                "scope": "Released text target first assembly; eager reference operations, exact FP4 streaming; generation smoke only, not quality/TPS/MTP/mixed-tier/HTTP acceptance",
            }
        ),
        flush=True,
    )
finally:
    runtime.close()
