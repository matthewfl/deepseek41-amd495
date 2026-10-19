"""Whole-target suffix scheduling admission against matched full execution."""

import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime

path = Path("records/suffix-prefill-target.json")
records = []
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=1152,
    expert_budget=96 << 30,
    context_budget=4 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_vector",
    bulk_prefill_gemm=True,
    fused_sparse_attention=True,
    batched_engram=True,
    indexer_workspace=2 << 30,
    dense_prefill_chunk_rows=2048,
    suffix_prefill=True,
    dense_vendor_budget=1 << 30,
    expert_vendor_workspace=512 << 20,
)
reference = []
reference_buffers = None
teacher = []
try:
    with torch.inference_mode():
        text = Path(
            "/home/llm-server/llm-lab/benchmarks/prompts/ds41/source-review-64k.txt"
        ).read_text()
        encoded = runtime.tokenizer.encode(text, add_special_tokens=True)[:1024]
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
                        scope="1024-token schedule/numerical admission; unequal cache loads; not 64K throughput or global quality",
                        records=records,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(record), flush=True)
            if mode == "full_confirm":
                assert all(x["total_variation"] == 0 for x in positions)
finally:
    runtime.close()
