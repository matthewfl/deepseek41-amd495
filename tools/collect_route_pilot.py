"""Small multi-topic accepted-route pilot; not a physical cache or TPS benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
from ds41_model import TargetRuntime
from ds41_routes import RouteJournal

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--tokens", type=int, choices=(32, 64, 128), default=64)
p.add_argument("--outputs", type=int, default=8)
a = p.parse_args()
if not 1 <= a.outputs <= 128:
    p.error("outputs must be 1..128")
texts = [
    (
        "math",
        "A sequence starts with 2 and 3. Each following term is the sum of the previous two terms. We compare an inductive proof with direct numerical examples and explain the invariant. ",
    ),
    (
        "code",
        "def accumulate(values):\n    total = 0\n    for value in values:\n        if value > 0:\n            total += value\n    return total\n# Explain the loop invariant and propose tests for empty and negative inputs.\n",
    ),
    (
        "story",
        "At dawn the traveler left the village and followed a narrow path into the forest. The old map showed a bridge beside the river, but the heavy rain had changed the landscape. ",
    ),
]
per_layer = len(texts) * (a.tokens + a.outputs)
journal = RouteJournal(per_layer=per_layer, max_pending=40 * per_layer)
r = TargetRuntime(
    a.catalog,
    max_context=max(128, a.tokens + a.outputs + 8),
    expert_budget=96 << 30,
    route_journal=journal,
)
cases = []


def save(status, error=None):
    data = dict(
        status=status,
        source_identity=r.checkpoint.metadata["source_identity"],
        main_expert_bytes=r.pool._bytes(("main", 0, 0)),
        limits=dict(prefill_tokens=a.tokens, maximum_output_tokens=a.outputs),
        expert_budget_bytes=r.pool.budget,
        kernel_profile="reference; no MTP",
        cases=cases,
        journal=journal.stats(),
        routes=journal.snapshot(),
        error=error,
        scope="Three synthetic topics, accepted logical routes with completion synchronization; no physical cache-traffic, representative workload or optimization-throughput claim",
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.output.with_suffix(a.output.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(a.output)


try:
    footprints = {
        r.pool._bytes(("main", layer, expert))
        for layer in range(r.args.n_layers)
        for expert in range(r.args.n_routed_experts)
    }
    if len(footprints) != 1:
        raise ValueError(
            "pilot coverage analysis requires uniform native expert footprints"
        )
    for name, passage in texts:
        r.reset()
        ids = r.tokenizer.encode(passage * a.tokens, add_special_tokens=True)[
            : a.tokens
        ]
        assert len(ids) == a.tokens
        value = torch.tensor([ids], device="cuda")
        request = r._contexts.contexts[r._contexts.active].request_id
        request_hash = hashlib.blake2b(request.encode(), digest_size=16).hexdigest()
        loads = r.pool.stats()["loads"]
        started = time.monotonic()
        output = []
        print(json.dumps(dict(event="start", topic=name)), file=sys.stderr, flush=True)
        for _ in range(a.outputs):
            token, logits, _ = r.forward(value, r.position)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("nonfinite pilot logits")
            output.append(int(token.item()))
            if output[-1] == r.tokenizer.eos_token_id:
                break
            value = token.reshape(1, 1)
        cases.append(
            dict(
                topic=name,
                request_hash=request_hash,
                input_token_ids=ids,
                output_token_ids=output,
                text=r.tokenizer.decode(output),
                traced_case_seconds=time.monotonic() - started,
                expert_loads=r.pool.stats()["loads"] - loads,
            )
        )
        stats = journal.stats()
        assert not any(
            stats[k]
            for k in (
                "dropped",
                "staging_evicted",
                "evicted",
                "pending",
                "transactions",
            )
        )
        save("RUNNING")
        print(
            json.dumps(
                dict(
                    event="complete",
                    topic=name,
                    accepted_rows=stats["accepted_route_rows"],
                )
            ),
            file=sys.stderr,
            flush=True,
        )
    expected = r.args.n_layers * sum(
        len(c["input_token_ids"]) + len(c["output_token_ids"]) - 1 for c in cases
    )
    assert (
        journal.stats()["accepted_route_rows"]
        == expected
        == journal.stats()["retained"]
    )
    save("COMPLETE")
except BaseException as error:
    save("FAILED", repr(error))
    raise
finally:
    r.close()
