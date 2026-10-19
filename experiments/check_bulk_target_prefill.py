"""Full target bulk-prefill admission; local numerical/speed screen, not 64K acceptance."""

import json
import time
from pathlib import Path
import torch
from ds41_model import TargetRuntime

out = Path("records/bulk-target-prefill-isolated.json")
records = []
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=256,
    expert_budget=96 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_vector",
    bulk_prefill_gemm=True,
    dense_vendor_budget=1 << 30,
    expert_vendor_workspace=512 << 20,
)
try:
    with torch.inference_mode():
        text = "Explain how a database transaction preserves consistency when two clients update the same account. Include locking, isolation, rollback, and a concrete example. "
        ids = torch.tensor(
            [runtime.tokenizer.encode(text * 2, add_special_tokens=True)], device="cuda"
        )
        reference = None
        for mode in ("native", "expert_bulk", "dense_bulk", "bulk", "native_confirm"):
            runtime.reset()
            runtime.dense_vendor.active = mode in ("dense_bulk", "bulk")
            # forward scopes activate configured executors, so disable through
            # allow_admission and dense budget, not temporary scope.active.
            runtime.set_dense_vendor_budget((1 << 30) if mode in ("dense_bulk", "bulk") else 0)
            runtime.pool.transient_fp4.allow_admission = mode in ("expert_bulk", "bulk")
            before = runtime.pool.stats()["loads"]
            torch.cuda.synchronize()
            start = time.monotonic()
            token, logits, _ = runtime.forward(ids, 0)
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            if reference is None:
                reference = logits.clone()
            p, q = reference.float().softmax(-1), logits.float().softmax(-1)
            record = dict(
                mode=mode,
                input_tokens=ids.numel(),
                seconds=seconds,
                prefill_tps=ids.numel() / seconds,
                first_token=int(token),
                expert_loads=runtime.pool.stats()["loads"] - before,
                logits_nmse=float(
                    (logits.float() - reference.float()).square().sum()
                    / reference.float().square().sum().clamp_min(1e-30)
                ),
                total_variation=float((p - q).abs().sum() / 2),
                dense_vendor=runtime.dense_vendor.stats(),
                expert_vendor=runtime.pool.transient_fp4.stats(),
            )
            records.append(record)
            out.write_text(
                json.dumps(
                    dict(
                        scope="short target admission; ordered cold then warm-cache candidate; not controlled TPS comparison or 64K acceptance",
                        records=records,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(record), flush=True)
finally:
    runtime.close()
