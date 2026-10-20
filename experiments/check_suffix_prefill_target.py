"""Whole-target suffix scheduling admission against matched full execution."""

import argparse
import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=1024)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--current-profile", action="store_true")
a = p.parse_args()
if not 257 <= a.tokens <= 2048 or a.report.exists():
    p.error("use257..2048tokens and a new report path")
path = a.report
records = []
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=a.tokens + 4,
    expert_budget=96 << 30,
    context_budget=4 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_vector",
    bulk_prefill_gemm=True,
    fused_sparse_attention=True,
    batched_engram=True,
    indexer_workspace=256 << 20,
    stable_index_ties=a.current_profile,
    fused_index_scores=a.current_profile,
    fused_hc=a.current_profile,
    native_hc_split=a.current_profile,
    expert_io_workers=32 if a.current_profile else 4,
    expert_prefetch_limit=32 if a.current_profile else 8,
    dense_prefill_chunk_rows=2048,
    suffix_prefill=True,
    dense_vendor_budget=1 << 30,
    expert_vendor_workspace=512 << 20,
)
reference = []
reference_buffers = None
teacher = []
try:
    if a.current_profile:
        runtime.set_compressor_projection(True)
        runtime.set_attention_score_reuse(True)
        runtime.set_engram_prefetch(512 << 20)
        runtime.enable_routed_wmma(chunk_rows=32768, fp4_decode="pair", stream_groups=8)
    with torch.inference_mode():
        text = Path(
            "/home/llm-server/llm-lab/benchmarks/prompts/ds41/source-review-64k.txt"
        ).read_text()
        encoded = runtime.tokenizer.encode(text, add_special_tokens=True)[: a.tokens]
        ids = torch.tensor([encoded], device="cuda")
        for mode in ("full", "suffix", "full_confirm"):
            runtime.reset()
            runtime.model.forward = (
                runtime.suffix_prefill
                if mode == "suffix"
                else runtime.suffix_prefill.original.__get__(
                    runtime.model, type(runtime.model)
                )
            )
            before = runtime.pool.stats()["loads"]
            value = ids
            positions = []
            for step in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                token, logits, _ = runtime.forward(value, runtime.position)
                torch.cuda.synchronize()
                seconds = time.monotonic() - start
                if mode == "full":
                    teacher.append(int(token))
                    reference.append(logits.clone())
                p, q = reference[step].float().softmax(-1), logits.float().softmax(-1)
                positions.append(
                    dict(
                        step=step,
                        seconds=seconds,
                        token=int(token),
                        total_variation=float((p - q).abs().sum() / 2),
                    )
                )
                if step == 0:
                    buffers = [
                        getattr(module, name).cpu().clone()
                        for module, name, _ in runtime._contexts.slots
                    ]
                    if reference_buffers is None:
                        reference_buffers = buffers
                    differences = []
                    for (module, name, _), actual, expected in zip(
                        runtime._contexts.slots, buffers, reference_buffers
                    ):
                        count = int((actual != expected).sum())
                        if name != "window_kv_cache":
                            assert not count, (mode, name, count)
                        if count:
                            finite = torch.isfinite(actual) & torch.isfinite(expected)
                            nmse = float(
                                (actual[finite].float() - expected[finite].float())
                                .square()
                                .sum()
                                / expected[finite]
                                .float()
                                .square()
                                .sum()
                                .clamp_min(1e-30)
                            )
                            differences.append(
                                dict(
                                    buffer=name,
                                    layer=getattr(module, "layer_id", None),
                                    different=count,
                                    nmse=nmse,
                                )
                            )
                value = torch.tensor([[teacher[step]]], device="cuda")
            record = dict(
                mode=mode,
                input_tokens=len(encoded),
                positions=positions,
                expert_loads=runtime.pool.stats()["loads"] - before,
                cache_differences=differences,
                suffix_stats=runtime.suffix_prefill.stats(),
                indexers=[s.stats() for s in runtime.query_indexers],
            )
            records.append(record)
            path.write_text(
                json.dumps(
                    dict(
                        scope="short schedule/numerical admission; unequal cache loads; not 64K throughput or global quality; compiled indexer QAT excluded to isolate schedule",
                        current_profile=a.current_profile,
                        status="running",
                        records=records,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(record), flush=True)
            if mode == "full_confirm":
                assert all(x["total_variation"] == 0 for x in positions)
        result = json.loads(path.read_text())
        suffix = next(r for r in records if r["mode"] == "suffix")
        assert all(
            x["total_variation"] <= 0.02 for x in suffix["positions"]
        ), "provisional schedule TV gate"
        result["status"] = "short_numerical_screen_pass"
        result["quality_qualified"] = False
        path.write_text(json.dumps(result, indent=2) + "\n")
except BaseException as error:
    result = json.loads(path.read_text()) if path.exists() else dict(records=records)
    result.update(status="failed", error=repr(error))
    path.write_text(json.dumps(result, indent=2) + "\n")
    raise
finally:
    runtime.close()
