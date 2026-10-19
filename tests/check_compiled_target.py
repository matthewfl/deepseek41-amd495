"""Complete target eager/compiled-region fidelity and warm timing screen."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=128, expert_budget=32 << 30)
try:
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )

    def run(*, timed=True):
        runtime.reset()
        tokens = []
        logits = []
        times = []
        position = 0
        value = ids
        before = runtime.pool.stats()["loads"]
        deadline = time.monotonic() + 600
        for _ in range(3):
            if timed and time.monotonic() > deadline:
                raise TimeoutError("request timing limit")
            started = time.monotonic()
            token, score, _ = runtime.forward(value, position)
            token_id = int(token.item())
            times.append(time.monotonic() - started)
            assert torch.isfinite(score).all()
            tokens.append(token_id)
            logits.append(score.cpu())
            position += value.shape[1]
            value = token.reshape(1, 1)
        return {
            "tokens": tokens,
            "logits": logits,
            "times_s": times,
            "expert_loads": runtime.pool.stats()["loads"] - before,
        }

    eager_warmup = run()
    eager = run()
    runtime.reset()
    runtime.set_compiled_math(True)
    # Compilation is outside timed benchmark acceptance. First execution may
    # generate kernels; the second run measures the already compiled regions.
    compilation_start = time.monotonic()
    compiled_warmup = run(timed=False)
    compile_warm_s = time.monotonic() - compilation_start
    compiled = run()
    assert eager["tokens"] == compiled["tokens"], (eager["tokens"], compiled["tokens"])
    comparisons = []
    for ref, got in zip(eager["logits"], compiled["logits"]):
        error = got - ref
        nmse = float(error.square().sum() / ref.square().sum().clamp_min(1e-30))
        comparisons.append(
            {"nmse": nmse, "max_abs_logit_error": float(error.abs().max())}
        )
    assert all(v["nmse"] == 0 for v in comparisons), comparisons
    result = {
        "status": "PASS",
        "source_identity": runtime.checkpoint.metadata["source_identity"],
        "regions": runtime.compiled_regions,
        "region_scope": "Inductor fullgraph expert/shared FFN and RMSNorm; HC and attention remain reference; CPU cache scheduling outside graphs",
        "cudagraphs": False,
        "tokens": eager["tokens"],
        "text": runtime.tokenizer.decode(eager["tokens"]),
        "expert_budget_bytes": 32 << 30,
        "eager_expert_loads": eager["expert_loads"],
        "compiled_expert_loads": compiled["expert_loads"],
        "eager_step_s": eager["times_s"],
        "compiled_step_s": compiled["times_s"],
        "compile_warm_execution_s": compile_warm_s,
        "logit_comparisons": comparisons,
        "eager_decode_tps": 2 / sum(eager["times_s"][1:]),
        "compiled_decode_tps": 2 / sum(compiled["times_s"][1:]),
        "scope": "Three-output short warm request, matched cache budget and per-step load counts; fidelity/performance screen, not a sustained benchmark or full adaptive-runtime acceptance",
    }
    print(json.dumps(result, indent=2))
finally:
    runtime.close()
