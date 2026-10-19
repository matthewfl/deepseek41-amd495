"""Short released-target replay with request-scoped raw Engram prefetch.

Checks integration/state, not text quality, long-context throughput or MTP speed.
"""

import json
from pathlib import Path
import signal
import time
import torch
from ds41_model import TargetRuntime

torch.set_num_threads(32)
report = dict(status="loading", scope=__doc__)
path = Path("records/engram-prefetch-runtime.json")


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


r = None
save()
try:
    began = time.monotonic()
    r = TargetRuntime(
        "cache/official-1017.sqlite",
        max_context=16,
        expert_budget=16 << 30,
        expert_io_workers=32,
        expert_prefetch_limit=32,
        stable_routing=True,
        ordered_hc=True,
        fused_hc=True,
        native_hc_split=True,
        batched_engram=True,
        native_linear_kernel="fp4_integer_fp8_vector",
    )
    report["loaded_seconds"] = time.monotonic() - began
    report["source_identity"] = r.checkpoint.metadata["source_identity"]
    ids = torch.tensor(
        [r.tokenizer.encode("The capital of France is", add_special_tokens=True)[:2]],
        device="cuda",
    )

    def deadline(signum, frame):
        raise TimeoutError("90-second short replay limit")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(90)
    with torch.inference_mode():
        report["status"] = "baseline"
        save()
        token, logits, hidden = r.forward(ids, 0)
        torch.cuda.synchronize()
        reference_logits = logits.clone()
        context = r._contexts.contexts[r._contexts.active]
        reference = [value.clone() for value in context.buffers]
        r.reset()
        r.set_engram_prefetch(8 << 20, min_tokens=1)
        report["status"] = "prefetch"
        save()
        actual, score, features = r.forward(ids, 0)
        torch.cuda.synchronize()
        report["prefetch"] = r.engram_prefetch.stats()
        report["comparison"] = dict(
            tokens_exact=torch.equal(actual, token),
            logits_exact=torch.equal(score, reference_logits),
            all_cache_bytes_exact=all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(reference, context.buffers)
            ),
        )
        assert all(report["comparison"].values())
        assert len(r.engram_prefetch.last) == 2 and all(
            j["consumed"] == 1 and j["closed"] for j in r.engram_prefetch.last
        )
        r.reset()
        r.set_engram_prefetch(0)
        replay, score, _ = r.forward(ids, 0)
        assert torch.equal(score, reference_logits) and torch.equal(replay, token)
        report["disabled_replay_exact"] = True
        report["operator_stats"] = r.native_kernel_stats()
        report["status"] = "pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    signal.alarm(0)
    if r is not None:
        r.close()
    save()
