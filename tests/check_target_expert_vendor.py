"""Opt-in expert-only prefill GEMM screen, retaining original control math."""

import argparse
import json
import time
import sys
import torch
from ds41_model import TargetRuntime
from ds41_codec import TextCodec
from ds41_quality import distribution_metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--grouped", action="store_true")
p.add_argument("--prefill-tokens", type=int, default=0)
a = p.parse_args()
if a.prefill_tokens and not 32 <= a.prefill_tokens <= 4096:
    p.error("larger prefill screen requires 32..4096 tokens")
context_limit = max(128, a.prefill_tokens + 8)
r = TargetRuntime(
    a.catalog,
    max_context=context_limit,
    expert_budget=96 << 30,
    expert_vendor_workspace=(128 if a.grouped else 32) << 20,
    expert_vendor_grouped=a.grouped,
)
try:
    assert r.pool.transient_fp4.grouped == a.grouped
    codec = TextCodec(a.source, max_context=context_limit)
    cases = [
        ("The capital of France is", " Paris."),
        ("The capital of Japan is", " Tokyo."),
        (
            codec.chat_prompt(
                [
                    dict(
                        role="user",
                        content="List the integers from 1 to 30, separated by commas.",
                    )
                ]
            ),
            None,
        ),
        (
            codec.chat_prompt(
                [
                    dict(
                        role="user",
                        content="Write a Python function that returns the larger of two integers.",
                    )
                ]
            ),
            None,
        ),
    ]
    if a.prefill_tokens:
        passage = "The research team measured memory traffic and computation separately. Each observation was recorded before comparing the results. "
        cases = [(passage * a.prefill_tokens, None)]
    rows = []
    valid = True
    total_calls = 0
    for case_index, (prompt, expected_text) in enumerate(cases):
        inputs = torch.tensor(
            [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
        )
        if a.prefill_tokens:
            inputs = inputs[:, : a.prefill_tokens].contiguous()
            assert inputs.shape[1] == a.prefill_tokens
            prompt = r.tokenizer.decode(inputs[0].tolist())
        reference = teacher = None
        runs = []
        for mode in ("native", "vendor", "native"):
            print(
                json.dumps(
                    dict(
                        event="mode_start",
                        case=case_index,
                        mode=mode,
                        prompt_tokens=inputs.shape[1],
                    )
                ),
                file=sys.stderr,
                flush=True,
            )
            r.reset()
            executor = r.pool.transient_fp4
            executor.allow_admission = mode == "vendor"
            before_calls = executor.calls
            before_loads = r.pool.stats()["loads"]
            value, logits, tokens, times = inputs, [], [], []
            for step in range(3):
                torch.cuda.synchronize(r.device)
                started = time.monotonic()
                token, score, _ = r.forward(value, r.position)
                torch.cuda.synchronize(r.device)
                times.append(time.monotonic() - started)
                tokens.append(int(token.item()))
                logits.append(score.cpu())
                assert not executor.active
                if step == 0:
                    prefill_calls = executor.calls
                else:
                    assert executor.calls == prefill_calls, "decode used transient GEMM"
                if teacher is None:
                    value = token.reshape(1, 1)
                else:
                    value = torch.tensor([[teacher[step]]], device="cuda")
            combined = torch.cat(logits)
            if reference is None:
                reference, teacher = combined, tokens
            quality = distribution_metrics(reference, combined)
            text = r.tokenizer.decode(tokens, skip_special_tokens=True)
            passes = (
                quality["top1_agreement"] == 1
                and quality["mean_total_variation"] <= 0.05
            )
            if expected_text is not None:
                passes = passes and text == expected_text
            valid = valid and passes
            used = executor.calls - before_calls
            total_calls += used
            runs.append(
                dict(
                    mode=mode,
                    quality=quality,
                    token_ids=tokens,
                    text=text,
                    screen_pass=passes,
                    vendor_calls=used,
                    prefill_tps=inputs.shape[1] / times[0],
                    decode_tps=2 / sum(times[1:]),
                    expert_loads=r.pool.stats()["loads"] - before_loads,
                )
            )
            print(
                json.dumps(
                    dict(
                        event="mode_end",
                        case=case_index,
                        mode=mode,
                        prefill_tps=runs[-1]["prefill_tps"],
                        decode_tps=runs[-1]["decode_tps"],
                        expert_loads=runs[-1]["expert_loads"],
                        screen_pass=passes,
                    )
                ),
                file=sys.stderr,
                flush=True,
            )
        rows.append(
            dict(
                prompt=prompt,
                prompt_tokens=inputs.shape[1],
                input_token_ids=inputs[0].tolist(),
                runs=runs,
            )
        )
    valid = valid and total_calls > 0
    print(
        json.dumps(
            dict(
                status="PASS" if valid else "QUALITY_FAIL",
                timing_completed_device_work=True,
                larger_prefill_tokens=a.prefill_tokens,
                rows=rows,
                expert_vendor=r.pool.transient_fp4.stats(),
                source_identity=r.checkpoint.metadata["source_identity"],
                scope="Three teacher-forced logit rows per recorded prompt; original control math, transient expert prefill only; small quality screen, not corpus/MTP/long-context qualification",
            ),
            indent=2,
        ),
        flush=True,
    )
    assert valid, "expert-only vendor quality screen failed"
finally:
    r.close()
