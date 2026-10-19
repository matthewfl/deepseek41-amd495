"""Real shared-model scheduler: simultaneous requests, tokens and cancellation."""

import argparse
import json
import time
from ds41_scheduler import Scheduler
from ds41_serving_backend import TargetBackend

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
prompts = ["The capital of France is", "The capital of Japan is"]
references = []
state = {}


def factory():
    backend = TargetBackend(a.catalog, max_context=128, expert_budget=32 << 30)
    state["backend"] = backend
    for prompt in prompts:
        sequence, _ = backend.begin(prompt, 2)
        try:
            references.append([backend.step(sequence)[0] for _ in range(2)])
        finally:
            backend.release(sequence)
    return backend


scheduler = Scheduler(factory, capacity=4, max_active=2, output_buffer=1)
try:
    # Requests may queue during loading; the owner handles all model operations.
    requests = [scheduler.submit(s, max_tokens=2) for s in prompts]
    scheduler.wait_ready(600)
    deadline = time.monotonic() + 600
    tokens = [[] for _ in requests]
    complete = set()
    while len(complete) < len(requests):
        assert time.monotonic() < deadline
        for index, request in enumerate(requests):
            if index in complete:
                continue
            try:
                event = request.read(0.01)
                if event is not None:
                    tokens[index].append(event.token_id)
            except StopIteration:
                complete.add(index)
    assert tokens == references, (tokens, references)
    assert all(r.terminal.reason == "length" for r in requests)
    cancelled = scheduler.submit(prompts[0], max_tokens=32)
    assert cancelled.read(120) is not None
    cancelled.cancel()
    assert cancelled.done.wait(120)
    assert cancelled.terminal.reason == "cancelled", cancelled.terminal
    # The worker releases the request before publishing terminal completion.
    runtime = state["backend"].runtime
    assert len(runtime._contexts.contexts) == 1
    print(
        json.dumps(
            dict(
                status="PASS",
                prompts=prompts,
                tokens=tokens,
                reference_tokens=references,
                completion_reasons=[r.terminal.reason for r in requests],
                prompt_tokens=[r.prompt_tokens for r in requests],
                cancelled_reason=cancelled.terminal.reason,
                remaining_contexts=len(runtime._contexts.contexts),
                memory_controller=state["backend"].memory.last,
                scope="Real exact-FP4 target on one scheduler owner; simultaneous serialized requests and cancellation, not HTTP/MTP/mixed-tier/TPS acceptance",
            ),
            indent=2,
        )
    )
finally:
    scheduler.close()
