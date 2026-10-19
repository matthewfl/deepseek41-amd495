"""Teacher-forced native-Q8 activation screen with unchanged official weights."""

import argparse
import json
import time
import torch
from ds41_model import TargetRuntime
from ds41_codec import TextCodec
from ds41_quality import distribution_metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
a = p.parse_args()
r = TargetRuntime(a.catalog, max_context=128, expert_budget=96 << 30)
try:
    codec = TextCodec(a.source, max_context=128)
    records = []
    for question in (
        "List the integers from 1 to 30, separated by commas.",
        "Write a Python function that returns the larger of two integers.",
    ):
        prompt = codec.chat_prompt([dict(role="user", content=question)])
        ids = torch.tensor(
            [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
        )
        teacher = []
        reference = None
        candidate_reference = None
        runs = []
        for mode in ("reference", "mxfp4_q8", "mxfp4_q8", "reference"):
            r.reset()
            r.set_native_linear_kernel(mode)
            before = r.pool.stats()["loads"]
            logits, times, output_ids = [], [], []
            value = ids
            for step in range(5):
                started = time.monotonic()
                output, score, _ = r.forward(value, r.position)
                token = int(output.item())
                times.append(time.monotonic() - started)
                output_ids.append(token)
                logits.append(score.cpu())
                if len(teacher) < 5:
                    teacher.append(token)
                value = torch.tensor([[teacher[step]]], device="cuda")
            combined = torch.cat(logits, dim=0)
            if reference is None:
                reference = combined
            if mode == "reference":
                assert torch.equal(combined, reference), "reference replay drift"
            elif candidate_reference is None:
                candidate_reference = combined
            else:
                assert torch.equal(
                    combined, candidate_reference
                ), "candidate replay drift"
            runs.append(
                dict(
                    mode=mode,
                    prefill_seconds=times[0],
                    prefill_tps=ids.shape[1] / times[0],
                    decode_seconds=sum(times[1:]),
                    decode_tps=4 / sum(times[1:]),
                    expert_loads=r.pool.stats()["loads"] - before,
                    argmax=output_ids,
                )
            )
        records.append(
            dict(
                prompt=question,
                prompt_tokens=ids.shape[1],
                quality=distribution_metrics(reference, candidate_reference),
                runs=runs,
            )
        )
    print(
        json.dumps(
            dict(
                status="SCREEN_COMPLETE",
                source_identity=r.checkpoint.metadata["source_identity"],
                records=records,
                scope="Two short teacher-forced prompts; Q8 main-expert activations, original FP4 weights, native FP8 dense/attention unchanged; not quality certification or default enablement",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    r.close()
