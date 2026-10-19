"""Short accepted-output comparison; requests capped externally at ten minutes."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime
from ds41_codec import TextCodec
from ds41_speculation import verify_batched_greedy

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--tokens", type=int, default=16)
p.add_argument("--warm-pairs", type=int, default=2)
a = p.parse_args()
if a.tokens < 2 or a.warm_pairs < 1:
    p.error("at least two output tokens and one warm pair required")
r = TargetRuntime(a.catalog, max_context=256, expert_budget=96 << 30, mtp=True)
try:
    codec = TextCodec(a.source, max_context=256)
    text = codec.chat_prompt(
        [
            dict(
                role="user",
                content="List the integers from 1 to 30, separated by commas. Do not skip any numbers.",
            )
        ]
    )
    inputs = torch.tensor(
        [r.tokenizer.encode(text, add_special_tokens=True)], device="cuda"
    )
    rows = []
    for mode in ("target",) + ("mtp", "target") * a.warm_pairs:
        r.reset()
        started = time.monotonic()
        current, _, hidden = r.forward(inputs)
        torch.cuda.synchronize()
        prefill_seconds = time.monotonic() - started
        # Seed is an MTP-only setup cost, reported separately and included in
        # request wall time rather than hidden in target prefill.
        seed_started = time.monotonic()
        if mode == "mtp":
            r.seed_draft(hidden)
        torch.cuda.synchronize()
        seed_seconds = time.monotonic() - seed_started
        tokens = [int(current.item())]
        accepted = blocks = positions = 0
        loads = r.pool.stats()["loads"]
        started = time.monotonic()
        while len(tokens) < a.tokens and tokens[-1] != r.tokenizer.eos_token_id:
            if mode == "mtp":
                proposals, _, _ = r.draft(current, hidden[:, -1:].contiguous())
                result = verify_batched_greedy(
                    r,
                    current,
                    hidden[:, -1:],
                    proposals,
                    max_tokens=a.tokens - len(tokens),
                    eos_id=r.tokenizer.eos_token_id,
                )
                tokens.extend(result.tokens)
                current, hidden = result.next_token, result.last_hidden
                accepted += result.accepted_draft
                positions += result.target_steps
                blocks += 1
            else:
                current, _, hidden = r.forward(current.reshape(1, 1), r.position)
                tokens.append(int(current.item()))
                positions += 1
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        rows.append(
            dict(
                mode=mode,
                prompt_tokens=inputs.shape[1],
                output_tokens=len(tokens),
                decode_steps=len(tokens) - 1,
                decode_seconds=seconds,
                accepted_output_tps=(len(tokens) - 1) / seconds,
                prefill_seconds=prefill_seconds,
                prefill_tps=inputs.shape[1] / prefill_seconds,
                draft_seed_seconds=seed_seconds,
                draft_blocks=blocks,
                accepted_proposals=accepted,
                target_positions_processed=positions,
                decode_expert_loads=r.pool.stats()["loads"] - loads,
                token_ids=tokens,
                text=r.tokenizer.decode(tokens),
            )
        )
        assert tokens == rows[0]["token_ids"], rows
    print(
        json.dumps(
            dict(
                status="PASS",
                greedy_outputs_exact=True,
                rows=rows,
                scope="Short single-stream native reference kernels; cache warmth/order reported, not long-context or representative workload acceptance",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    r.close()
