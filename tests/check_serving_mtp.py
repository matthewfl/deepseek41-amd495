"""Real target versus MTP adapter, interleaved independent request contexts."""

import argparse
import json
from pathlib import Path
import sys
import time
from ds41_serving_backend import TargetBackend
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--plain-capitals", action="store_true")
p.add_argument("--grouped-prefill", action="store_true")
p.add_argument("--stable-routing", action="store_true")
p.add_argument("--source-math", action="store_true")
p.add_argument("--ordered-hc", action="store_true")
p.add_argument("--routed-wmma", action="store_true")
p.add_argument("--routed-small-batches", action="store_true")
p.add_argument("--fused-hc", action="store_true")
p.add_argument("--native-hc-split", action="store_true")
p.add_argument("--stable-index-ties", action="store_true")
p.add_argument("--report", type=Path)
p.add_argument(
    "--native-linear-kernel",
    choices=(
        "reference",
        "fp4_integer",
        "fp4_integer_fp8_tiled",
        "fp4_integer_fp8_vector",
    ),
    default="reference",
)
a = p.parse_args()
if a.routed_small_batches and not a.routed_wmma:
    p.error("small batches require routed WMMA")
if a.grouped_prefill and a.plain_capitals:
    p.error("combined grouped exercise requires longer prompts")
if a.grouped_prefill and not (a.stable_routing and a.source_math):
    p.error("combined grouped qualification requires stable source routing")
b = TargetBackend(
    a.catalog,
    memory_controller=False,
    speculation=True,
    native_linear_kernel=a.native_linear_kernel,
    deterministic_math=not a.source_math,
    stable_routing=a.stable_routing,
    ordered_hc=a.ordered_hc,
    fused_hc=a.fused_hc,
    native_hc_split=a.native_hc_split,
    indexer_workspace=(64 << 20) if a.stable_index_ties else 0,
    stable_index_ties=a.stable_index_ties,
    dense_vendor_grouped=a.grouped_prefill,
    dense_vendor_budget=(12 << 30) if a.grouped_prefill else 0,
    expert_vendor_grouped=a.grouped_prefill,
    expert_vendor_workspace=(128 << 20) if a.grouped_prefill else 0,
    max_context=128,
    expert_budget=96 << 30,
    context_budget=512 << 20,
)
active = []
try:
    if a.routed_wmma:
        b.runtime.enable_routed_wmma(small_batches=a.routed_small_batches)
    codec = TextCodec(a.source, max_context=128)
    prompts = [
        codec.chat_prompt(
            [
                dict(
                    role="user",
                    content=x
                    + (
                        " This is for a careful introductory programming lesson. Keep the output readable, "
                        "use conventional formatting, and avoid unnecessary commentary. The examples should "
                        "be straightforward enough for a beginner to follow and check by hand."
                        if a.grouped_prefill
                        else ""
                    ),
                )
            ]
        )
        for x in (
            "List the integers from 1 to 30, separated by commas.",
            "Write a Python function that returns the larger of two integers.",
        )
    ]
    if a.plain_capitals:
        prompts = ["The capital of France is", "The capital of Japan is"]
    output_limit = 3 if a.plain_capitals else 7
    reference = []
    b.speculation = False
    for prompt in prompts:
        sequence, _ = b.begin(prompt, output_limit)
        active.append(sequence)
        output = []
        for _ in range(output_limit):
            token, stopped = b.step(sequence)
            output.append(token)
            if stopped:
                break
        reference.append(output)
        b.release(sequence)
        active.remove(sequence)
        print("reference complete", file=sys.stderr, flush=True)
    if a.plain_capitals:
        decoded = [
            b.runtime.tokenizer.decode(x, skip_special_tokens=True) for x in reference
        ]
        assert decoded == [" Paris.", " Tokyo."], decoded
    b.speculation = True
    output = [[], []]
    for prompt in prompts:
        sequence, _ = b.begin(prompt, output_limit)
        active.append(sequence)
    started = time.monotonic()
    stopped = [False, False]
    for _ in range(output_limit):
        for i, sequence in enumerate(active):
            if not stopped[i]:
                token, stopped[i] = b.step(sequence)
                output[i].append(token)
    if a.grouped_prefill:
        assert b.runtime.dense_vendor.calls > 0, "dense candidate never executed"
        assert b.runtime.pool.transient_fp4.calls > 0, "expert candidate never executed"
    if a.ordered_hc:
        assert b.runtime.hc_projection.calls > 0, "ordered HC candidate never executed"
    result = dict(
        status="PASS" if output == reference else "TOKEN_DIFF",
        native_linear_kernel=a.native_linear_kernel,
        routed_wmma=a.routed_wmma,
        routed_small_batches=a.routed_small_batches,
        small_batch_calls=b.runtime.pool.routed_small_batch_calls,
        generation=dict(b.generation),
        ordered_hc=a.ordered_hc,
        hc_projection=(
            None if b.runtime.hc_projection is None else b.runtime.hc_projection.stats()
        ),
        reference=reference,
        speculative=output,
        remaining=[s.remaining for s in active],
        pending=[len(s.pending) for s in active],
        interleaved_seconds=time.monotonic() - started,
        scope="Two interleaved adapter requests; not HTTP transport or representative throughput",
        plain_capitals=a.plain_capitals,
        controlled_math=not a.source_math,
        stable_routing=a.stable_routing,
        grouped_prefill=a.grouped_prefill,
        dense_vendor=(
            None if b.runtime.dense_vendor is None else b.runtime.dense_vendor.stats()
        ),
        expert_vendor=(
            None
            if b.runtime.pool.transient_fp4 is None
            else b.runtime.pool.transient_fp4.stats()
        ),
        factual_capitals_checked=a.plain_capitals,
        decoded_reference=[b.runtime.tokenizer.decode(x) for x in reference],
        decoded_speculative=[b.runtime.tokenizer.decode(x) for x in output],
    )
    if a.routed_small_batches and b.runtime.pool.routed_small_batch_calls == 0:
        result["status"] = "NOT_EXERCISED"
    if a.report is not None:
        a.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if a.routed_small_batches:
        assert (
            b.runtime.pool.routed_small_batch_calls > 0
        ), "no small target verification batch exercised"
    assert output == reference, "speculative serving differs from target"
    assert all(s.remaining == 0 or stopped[i] for i, s in enumerate(active))
finally:
    for sequence in active:
        b.release(sequence)
    b.close()
