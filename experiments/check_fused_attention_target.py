"""Full target numerical admission for fused attention; not 64K throughput."""

import json
import time
from pathlib import Path
import torch
from ds41_model import TargetRuntime
from ds41_official_kernels import sparse_attn as reference_attention

records = []
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=256,
    expert_budget=96 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_vector",
    fused_sparse_attention=True,
)
try:
    with torch.inference_mode():
        text = "Explain how a database transaction preserves consistency when two clients update the same account. Include locking, isolation, rollback, and a concrete example. "
        ids = torch.tensor(
            [runtime.tokenizer.encode(text * 2, add_special_tokens=True)], device="cuda"
        )
        teacher = []
        reference = []
        for mode in ("native", "fused", "native_confirm"):
            runtime.reset()
            for layer in runtime.model.layers:
                layer.attn.sparse_attention = (
                    runtime.fused_attention if mode == "fused" else reference_attention
                )
            before = runtime.pool.stats()["loads"]
            calls = runtime.fused_attention.calls
            positions = []
            values = ids
            for step in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                token, logits, _ = runtime.forward(values, runtime.position)
                torch.cuda.synchronize()
                seconds = time.monotonic() - start
                if mode == "native":
                    reference.append(logits.clone())
                    teacher.append(int(token))
                p, q = reference[step].float().softmax(-1), logits.float().softmax(-1)
                positions.append(
                    dict(
                        step=step,
                        seconds=seconds,
                        token=int(token),
                        logits_nmse=float(
                            (logits.float() - reference[step].float()).square().sum()
                            / reference[step].float().square().sum().clamp_min(1e-30)
                        ),
                        total_variation=float((p - q).abs().sum() / 2),
                    )
                )
                values = torch.tensor([[teacher[step]]], device="cuda")
            record = dict(
                mode=mode,
                input_tokens=ids.numel(),
                positions=positions,
                expert_loads=runtime.pool.stats()["loads"] - before,
                fused_calls=runtime.fused_attention.calls - calls,
                attention=runtime.fused_attention.stats(),
            )
            if mode == "fused":
                assert record["fused_calls"] > 0
            if mode == "native_confirm":
                assert all(v["total_variation"] == 0 for v in positions)
            records.append(record)
            Path("records/fused-attention-target.json").write_text(
                json.dumps(
                    dict(
                        scope="short teacher-forced target admission; cache loads differ; no 64K or quality claim",
                        records=records,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(record), flush=True)
finally:
    runtime.close()
