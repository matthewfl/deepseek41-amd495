"""Teacher-forced bounded vendor dense cache with original FP8 operand values."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime
from ds41_codec import TextCodec
from ds41_quality import distribution_metrics
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument(
    "--stable-blas",
    action="store_true",
    help="scope deterministic full-accumulation BLAS without replacing source control operators",
)
p.add_argument("--stable-routing", action="store_true")
p.add_argument("--expert-grouped", action="store_true")
p.add_argument("--grouped", action="store_true")
p.add_argument("--decode-vendor", action="store_true")
p.add_argument("--source-math", action="store_true")
p.add_argument("--progress", type=Path, help="atomic per-run diagnostic checkpoint")
p.add_argument("--vendor-gib", type=int, default=1)
a = p.parse_args()
if a.expert_grouped and not a.grouped:
    p.error("combined expert screen requires grouped dense projection")
if a.grouped and a.decode_vendor:
    p.error("grouped vendor mode is prefill-only")
if a.source_math and a.vendor_gib and not a.grouped:
    p.error("vendor cache currently requires the deterministic control profile")
with vendor_math() if a.stable_blas else nullcontext():
    r = TargetRuntime(
        a.catalog,
        max_context=128,
        expert_budget=96 << 30,
        deterministic_math=not a.source_math,
        stable_routing=a.stable_routing,
        dense_vendor_prefill_only=not a.decode_vendor,
        dense_vendor_grouped=a.grouped,
        expert_vendor_grouped=a.expert_grouped,
        expert_vendor_workspace=(128 << 20) if a.expert_grouped else 0,
    )
    try:
        codec = TextCodec(a.source, max_context=128)
        records = []
        replay_exact = True

        def save_progress():
            if a.progress is None:
                return
            payload = dict(
                status="RUNNING",
                source_identity=r.checkpoint.metadata["source_identity"],
                grouped=a.grouped,
                deterministic_math=not a.source_math,
                timing_completed_device_work=True,
                records=records,
                scope="Partial paired screen; incomplete comparisons are not acceptance",
            )
            temporary = a.progress.with_suffix(a.progress.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n")
            temporary.replace(a.progress)

        for question in (
            "List the integers from 1 to 30, separated by commas.",
            "Write a Python function that returns the larger of two integers.",
        ):
            if a.grouped:
                question += (
                    " This is for a careful introductory programming lesson. "
                    "Keep the output readable, use conventional formatting, and avoid "
                    "unnecessary commentary. The examples should be straightforward "
                    "enough for a beginner to follow and check by hand."
                )
            prompt = codec.chat_prompt([dict(role="user", content=question)])
            ids = torch.tensor(
                [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
            )
            if a.grouped:
                assert (
                    ids.shape[1] >= 32
                ), "grouped screen did not activate minimum-row dispatch"
            teacher = []
            reference = None
            candidate_reference = None
            runs = []
            if a.progress is not None:
                records.append(
                    dict(prompt=question, prompt_tokens=ids.shape[1], runs=runs)
                )
            for mode in ("reference", "vendor", "vendor", "reference"):
                r.reset()
                r.set_dense_vendor_budget(
                    (a.vendor_gib << 30) if mode == "vendor" else 0
                )
                expert = r.pool.transient_fp4
                if expert is not None:
                    expert.allow_admission = mode == "vendor"
                expert_calls_before = 0 if expert is None else expert.calls
                calls_before = r.dense_vendor.calls
                before = r.pool.stats()["loads"]
                logits, times, output_ids = [], [], []
                value = ids
                for step in range(5):
                    torch.cuda.synchronize(r.device)
                    started = time.monotonic()
                    output, score, _ = r.forward(value, r.position)
                    torch.cuda.synchronize(r.device)
                    token = int(output.item())
                    times.append(time.monotonic() - started)
                    assert bool(
                        torch.isfinite(score).all()
                    ), "nonfinite teacher-forced logits"
                    output_ids.append(token)
                    logits.append(score.cpu())
                    if len(teacher) < 5:
                        teacher.append(token)
                    value = torch.tensor([[teacher[step]]], device="cuda")
                combined = torch.cat(logits, dim=0)
                if reference is None:
                    reference = combined
                if mode == "reference":
                    within_mode_exact = torch.equal(combined, reference)
                elif candidate_reference is None:
                    candidate_reference = combined
                    within_mode_exact = True
                else:
                    within_mode_exact = torch.equal(combined, candidate_reference)
                replay_exact = replay_exact and within_mode_exact
                runs.append(
                    dict(
                        mode=mode,
                        dense_vendor=r.dense_vendor.stats(),
                        dense_vendor_calls=r.dense_vendor.calls - calls_before,
                        expert_vendor=None if expert is None else expert.stats(),
                        expert_vendor_calls=(
                            0 if expert is None else expert.calls - expert_calls_before
                        ),
                        within_mode_replay_exact=within_mode_exact,
                        replay_quality=(
                            None
                            if within_mode_exact
                            else distribution_metrics(
                                (
                                    reference
                                    if mode == "reference"
                                    else candidate_reference
                                ),
                                combined,
                            )
                        ),
                        prefill_seconds=times[0],
                        prefill_tps=ids.shape[1] / times[0],
                        decode_seconds=sum(times[1:]),
                        decode_tps=4 / sum(times[1:]),
                        expert_loads=r.pool.stats()["loads"] - before,
                        argmax=output_ids,
                    )
                )
                save_progress()
            if a.grouped:
                assert all(
                    run["dense_vendor_calls"] > 0
                    for run in runs
                    if run["mode"] == "vendor"
                ), "grouped candidate never executed"
            if a.expert_grouped:
                assert all(
                    run["expert_vendor_calls"] > 0
                    for run in runs
                    if run["mode"] == "vendor"
                ), "expert candidate never executed"
                assert all(
                    run["expert_vendor_calls"] == 0
                    for run in runs
                    if run["mode"] == "reference"
                ), "expert acceleration leaked into reference"
            record = dict(
                prompt=question,
                prompt_tokens=ids.shape[1],
                quality=distribution_metrics(reference, candidate_reference),
                runs=runs,
            )
            if a.progress is None:
                records.append(record)
            else:
                records[-1] = record
                save_progress()
        print(
            json.dumps(
                dict(
                    status="SCREEN_COMPLETE" if replay_exact else "REPLAY_DIFF",
                    within_mode_replay_exact=replay_exact,
                    timing_completed_device_work=True,
                    deterministic_math=not a.source_math,
                    prefill_only=not a.decode_vendor,
                    grouped=a.grouped,
                    stable_blas=a.stable_blas,
                    stable_routing=a.stable_routing,
                    expert_grouped=a.expert_grouped,
                    source_identity=r.checkpoint.metadata["source_identity"],
                    records=records,
                    scope="Two short teacher-forced prompts; Derived BF16 dense cache, source FP8 operands preserved, native FP4 experts with optional grouped candidate; not quality certification or default enablement",
                ),
                indent=2,
            ),
            flush=True,
        )
        assert replay_exact, "within-mode replay drift; see emitted diagnosis"
    finally:
        r.close()
