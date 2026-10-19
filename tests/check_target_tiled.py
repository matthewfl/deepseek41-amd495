"""One-load warm A/B native target screen for exact FP8 register tiling."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=128, expert_budget=64 << 30)
try:
    prompt = "Count from one to twenty, separated by commas:"
    ids = torch.tensor(
        [runtime.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
    )

    def run(mode):
        runtime.reset()
        runtime.set_native_linear_kernel(mode)
        outputs, logits, timings = [], [], []
        value, position = ids, 0
        before = runtime.pool.stats()["loads"]
        deadline = time.monotonic() + 600
        for _ in range(8):
            assert time.monotonic() < deadline
            start = time.monotonic()
            output, score, _ = runtime.forward(value, position)
            token = int(output.item())
            timings.append(time.monotonic() - start)
            logits.append(score.cpu())
            outputs.append(token)
            position += value.shape[1]
            value = output.reshape(1, 1)
            if token == runtime.tokenizer.eos_token_id:
                break
        return dict(
            tokens=outputs,
            logits=logits,
            times=timings,
            loads=runtime.pool.stats()["loads"] - before,
        )

    run("reference")
    run("fp8_tiled")
    records = []
    reference = None
    for mode in ("reference", "fp8_tiled", "fp8_tiled", "reference"):
        result = run(mode)
        assert result["loads"] == 0, result["loads"]
        assert len(result["tokens"]) >= 4, result["tokens"]
        if reference is None:
            reference = result
        assert result["tokens"] == reference["tokens"]
        assert all(
            torch.equal(x, y) for x, y in zip(result["logits"], reference["logits"])
        )
        records.append(
            dict(
                mode=mode,
                tokens=result["tokens"],
                prefill_s=result["times"][0],
                decode_step_s=result["times"][1:],
                expert_loads=0,
                logits_exact=True,
            )
        )

    def rates(mode):
        runs = [r for r in records if r["mode"] == mode]
        return dict(
            prefill_tps=len(ids[0]) * len(runs) / sum(r["prefill_s"] for r in runs),
            decode_tps=sum(len(r["decode_step_s"]) for r in runs)
            / sum(sum(r["decode_step_s"]) for r in runs),
        )

    old, new = rates("reference"), rates("fp8_tiled")
    print(
        json.dumps(
            dict(
                status="PASS",
                source_identity=runtime.checkpoint.metadata["source_identity"],
                prompt=prompt,
                input_tokens=ids.shape[1],
                text=runtime.tokenizer.decode(reference["tokens"]),
                reference=old,
                fp8_tiled=new,
                decode_speedup=new["decode_tps"] / old["decode_tps"],
                prefill_speedup=new["prefill_tps"] / old["prefill_tps"],
                records=records,
                scope="Short warm one-stream A/B/A eager native target screen, exact logits, fixed precision and zero expert loads; not sustained long-context/adaptive/MTP acceptance or good-TPS claim",
            ),
            indent=2,
        )
    )
finally:
    runtime.close()
