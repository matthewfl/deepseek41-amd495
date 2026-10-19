"""Isolated compiled HC mixes, existing native kernels and stable source routing."""

import json
import time
from types import MethodType
import torch
from ds41_model import TargetRuntime
from ds41_compiled import CompiledMath
from ds41_quality import distribution_metrics

r = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=128,
    expert_budget=96 << 30,
    stable_routing=True,
    native_linear_kernel="fp4_integer_fp8_tiled",
)
compiled = CompiledMath(hc_strategy="short_reduction")
blocks = list(r.model.layers)


def mixes(block, x, fn, scale, base):
    return compiled.hc_mixes(
        x,
        fn,
        scale,
        base,
        block.norm_eps,
        block.hc_mult,
        block.hc_sinkhorn_iters,
        block.hc_eps,
    )


def select(enabled):
    for block in blocks:
        if "hc_mixes" in block.__dict__:
            delattr(block, "hc_mixes")
        if enabled:
            block.hc_mixes = MethodType(mixes, block)


records = []
try:
    with torch.inference_mode():
        for prompt in (
            "Count from one to twenty, separated by commas:",
            "The capital of France is",
        ):
            ids = torch.tensor(
                [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
            )
            teacher = []

            def run(mode):
                r.reset()
                select(mode == "compiled_hc")
                before = r.pool.stats()["loads"]
                logits, times, tokens = [], [], []
                value = ids
                for step in range(6):
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    output, score, _ = r.forward(value, r.position)
                    torch.cuda.synchronize()
                    times.append(time.monotonic() - started)
                    token = int(output.item())
                    tokens.append(token)
                    logits.append(score.cpu())
                    if len(teacher) < 6:
                        teacher.append(token)
                    value = torch.tensor([[teacher[step]]], device="cuda")
                return dict(
                    mode=mode,
                    logits=torch.cat(logits),
                    argmax=tokens,
                    prefill_seconds=times[0],
                    prefill_tps=ids.shape[1] / times[0],
                    decode_step_seconds=times[1:],
                    decode_tps=5 / sum(times[1:]),
                    expert_loads=r.pool.stats()["loads"] - before,
                )

            warmups = []
            for mode in ("reference", "compiled_hc"):
                result = run(mode)
                warmups.append({k: v for k, v in result.items() if k != "logits"})
            previous = {}
            runs = []
            for mode in ("reference", "compiled_hc", "compiled_hc", "reference"):
                result = run(mode)
                logits = result.pop("logits")
                if mode in previous:
                    assert torch.equal(logits, previous[mode]), mode + " replay drift"
                previous[mode] = logits
                assert result["expert_loads"] == 0, result
                runs.append(result)
                print(json.dumps(dict(progress=result)), flush=True)
            records.append(
                dict(
                    prompt=prompt,
                    input_tokens=ids.shape[1],
                    warmups=warmups,
                    runs=runs,
                    quality=distribution_metrics(
                        previous["reference"], previous["compiled_hc"]
                    ),
                )
            )
        print(
            json.dumps(
                dict(
                    status="SCREEN_COMPLETE",
                    records=records,
                    source_identity=r.checkpoint.metadata["source_identity"],
                    scope="Two short teacher-forced prompts, compilation/warmup separated, exact repeats within each mode, warm zero-load target. Isolated instance HC patch; not production integration, MTP, adaptive or model quality acceptance.",
                ),
                indent=2,
            ),
            flush=True,
        )
finally:
    select(False)
    r.close()
