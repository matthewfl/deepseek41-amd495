"""Separate compiled-region numerical effects using fixed teacher-forced IDs."""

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
    prompt = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )

    def run():
        runtime.reset()
        outputs = []
        times = []
        for pos, value in [
            (0, prompt),
            (prompt.shape[1], torch.tensor([[11111]], device="cuda")),
            (prompt.shape[1] + 1, torch.tensor([[16]], device="cuda")),
        ]:
            start = time.monotonic()
            _, scores, _ = runtime.forward(value, pos)
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
            outputs.append(scores.cpu())
        return outputs, times

    reference, _ = run()
    reports = []
    for regions in [
        ("experimental_hc",),
        ("rms",),
        ("expert",),
        ("experimental_hc", "rms", "expert"),
    ]:
        runtime.reset()
        runtime.set_compiled_math(True, regions=regions)
        before = time.monotonic()
        actual, times = run()
        comparisons = []
        for ref, got in zip(reference, actual):
            error = got - ref
            top = torch.topk(ref, 5).indices.flatten().tolist()
            best = torch.topk(got, 5).indices.flatten().tolist()
            comparisons.append(
                {
                    "nmse": float(
                        error.square().sum() / ref.square().sum().clamp_min(1e-30)
                    ),
                    "max_abs_error": float(error.abs().max()),
                    "reference_top5": [
                        (i, runtime.tokenizer.decode([i]), float(ref[0, i]))
                        for i in top
                    ],
                    "compiled_top5": [
                        (i, runtime.tokenizer.decode([i]), float(got[0, i]))
                        for i in best
                    ],
                }
            )
        reports.append(
            {
                "regions": regions,
                "warm_execution_s": time.monotonic() - before,
                "step_s_including_first_compile": times,
                "comparisons": comparisons,
            }
        )
        print(
            json.dumps(
                {"completed_regions": regions, "nmse": [c["nmse"] for c in comparisons]}
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "status": "DIAGNOSTIC",
                "source_identity": runtime.checkpoint.metadata["source_identity"],
                "reports": reports,
                "scope": "Fixed teacher-forced prefix/Paris/period; region isolation and logit drift, not a quality-pass or performance benchmark",
            },
            indent=2,
        ),
        flush=True,
    )
finally:
    runtime.close()
