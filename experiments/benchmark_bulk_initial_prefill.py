"""Bounded whole-target prefill pilot; no prefix reuse, native source weights.

Uses a token-counted prefix of the frozen64K source prompt. Direct inference,
not HTTP/template-equivalent acceptance. Experimental bulk/fused numerics.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=8192)
p.add_argument("--decode", type=int, default=16)
p.add_argument("--expert-gib", type=int, default=96)
p.add_argument("--indexer-workspace-mib", type=int, default=0)
p.add_argument("--dense-chunk-rows", type=int, default=128)
p.add_argument("--routed-wmma", action="store_true")
p.add_argument("--report", type=Path)
a = p.parse_args()
if not 1 <= a.tokens <= 65553 or not 2 <= a.decode <= 128:
    p.error("bounded token/decode counts required")
path = a.report or Path(f"records/bulk-initial-{a.tokens}.json")
report = dict(
    status="loading",
    requested_tokens=a.tokens,
    decode_tokens=a.decode,
    expert_gib=a.expert_gib,
    indexer_workspace_mib=a.indexer_workspace_mib,
    dense_chunk_rows=a.dense_chunk_rows,
    routed_wmma=a.routed_wmma,
    scope="direct initial-prefill pilot; original native weight storage, experimental full-GEMM/fused-attention accumulation; no global quality claim",
    layers=[],
)


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


save()
started = time.monotonic()
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=a.tokens + a.decode,
    expert_budget=a.expert_gib << 30,
    context_budget=4 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_vector",
    bulk_prefill_gemm=True,
    fused_sparse_attention=True,
    batched_engram=True,
    dense_vendor_budget=1 << 30,
    expert_vendor_workspace=512 << 20,
    indexer_workspace=a.indexer_workspace_mib << 20,
    dense_prefill_chunk_rows=a.dense_chunk_rows,
)
if a.routed_wmma:
    runtime.enable_routed_wmma()
handles = []
try:
    with torch.inference_mode():
        prompt = Path(
            "/home/llm-server/llm-lab/benchmarks/prompts/ds41/source-review-64k.txt"
        ).read_text()
        encoded = runtime.tokenizer.encode(prompt, add_special_tokens=True)
        if len(encoded) < a.tokens:
            raise ValueError("frozen source shorter than requested token count")
        ids = torch.tensor([encoded[: a.tokens]], device="cuda")
        report.update(
            status="prefill",
            loaded_seconds=time.monotonic() - started,
            actual_tokens=ids.numel(),
            source_identity=runtime.checkpoint.metadata["source_identity"],
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            input_ids_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        )
        before = runtime.pool.stats()["loads"]
        prefill_started = time.monotonic()

        def pre(layer, inputs):
            report["layers"].append(
                dict(
                    layer=layer.layer_id,
                    entered_seconds=time.monotonic() - prefill_started,
                )
            )
            save()

        def post(layer, inputs, output):
            report["layers"][-1]["submitted_seconds"] = (
                time.monotonic() - prefill_started
            )
            save()

        for layer in runtime.model.layers:
            handles.extend(
                [
                    layer.register_forward_pre_hook(pre),
                    layer.register_forward_hook(post),
                ]
            )
        torch.cuda.synchronize()
        prefill_started = time.monotonic()
        token, logits, _ = runtime.forward(ids, 0)
        torch.cuda.synchronize()
        seconds = time.monotonic() - prefill_started
        report.update(
            status="decode",
            prefill_seconds=seconds,
            prefill_tps=ids.numel() / seconds,
            prefill_expert_loads=runtime.pool.stats()["loads"] - before,
        )
        for handle in handles:
            handle.remove()
        handles = []
        output = [int(token)]
        times = []
        for _ in range(a.decode - 1):
            next_ids = torch.tensor([[output[-1]]], device="cuda")
            torch.cuda.synchronize()
            step = time.monotonic()
            token, logits, _ = runtime.forward(next_ids, runtime.position)
            torch.cuda.synchronize()
            times.append(time.monotonic() - step)
            output.append(int(token))
            report.update(
                decode_steps=len(times),
                decode_seconds=sum(times),
                decode_tps=len(times) / sum(times),
            )
            save()
        report.update(
            status="complete",
            output_ids=output,
            output_text=runtime.tokenizer.decode(output),
            decode_step_seconds=times,
            native_operators=runtime.native_kernel_stats(),
            dense_vendor=runtime.dense_vendor.stats(),
            expert_vendor=runtime.pool.transient_fp4.stats(),
            expert_cache=runtime.pool.stats(),
            checkpoint=runtime.checkpoint.stats(),
        )
        save()
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("layers", "expert_cache", "native_operators")
                }
            ),
            flush=True,
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
finally:
    for handle in handles:
        handle.remove()
    runtime.close()
