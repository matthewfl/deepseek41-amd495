"""Real target versus MTP adapter, interleaved independent request contexts."""

import argparse
import json
import sys
import time
from ds41_serving_backend import TargetBackend
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--plain-capitals", action="store_true")
p.add_argument("--stable-routing", action="store_true")
p.add_argument("--source-math", action="store_true")
a = p.parse_args()
b = TargetBackend(
    a.catalog,
    memory_controller=False,
    speculation=True,
    deterministic_math=not a.source_math,
    stable_routing=a.stable_routing,
    max_context=128,
    expert_budget=96 << 30,
    context_budget=512 << 20,
)
active = []
try:
    codec = TextCodec(a.source, max_context=128)
    prompts = [
        codec.chat_prompt([dict(role="user", content=x)])
        for x in (
            "List the integers from 1 to 30, separated by commas.",
            "Write a Python function that returns the larger of two integers.",
        )
    ]
    if a.plain_capitals:
        prompts = ["The capital of France is", "The capital of Japan is"]
    output_limit = 3 if a.plain_capitals else 7
    reference = []
    b.speculation = False
    for prompt in prompts:
        sequence, _ = b.begin(prompt, output_limit)
        active.append(sequence)
        output = []
        for _ in range(output_limit):
            token, stopped = b.step(sequence)
            output.append(token)
            if stopped:
                break
        reference.append(output)
        b.release(sequence)
        active.remove(sequence)
        print("reference complete", file=sys.stderr, flush=True)
    if a.plain_capitals:
        decoded = [
            b.runtime.tokenizer.decode(x, skip_special_tokens=True) for x in reference
        ]
        assert decoded == [" Paris.", " Tokyo."], decoded
    b.speculation = True
    output = [[], []]
    for prompt in prompts:
        sequence, _ = b.begin(prompt, output_limit)
        active.append(sequence)
    started = time.monotonic()
    stopped = [False, False]
    for _ in range(output_limit):
        for i, sequence in enumerate(active):
            if not stopped[i]:
                token, stopped[i] = b.step(sequence)
                output[i].append(token)
    result = dict(
        status="PASS" if output == reference else "TOKEN_DIFF",
        reference=reference,
        speculative=output,
        remaining=[s.remaining for s in active],
        pending=[len(s.pending) for s in active],
        interleaved_seconds=time.monotonic() - started,
        scope="Two interleaved adapter requests; not HTTP transport or representative throughput",
        plain_capitals=a.plain_capitals,
        controlled_math=not a.source_math,
        stable_routing=a.stable_routing,
        factual_capitals_checked=a.plain_capitals,
        decoded_reference=[b.runtime.tokenizer.decode(x) for x in reference],
        decoded_speculative=[b.runtime.tokenizer.decode(x) for x in output],
    )
    print(json.dumps(result, indent=2), flush=True)
    assert output == reference, "speculative serving differs from target"
    assert all(s.remaining == 0 or stopped[i] for i, s in enumerate(active))
finally:
    for sequence in active:
        b.release(sequence)
    b.close()
