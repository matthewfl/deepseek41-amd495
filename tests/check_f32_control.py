"""Full-F32 control projection, accuracy, batch invariance and timing."""

import json
import torch
from ds41_native import NativeOps
from ds41_vendor import vendor_math

torch.set_num_threads(32)
torch.manual_seed(49532)
ops = NativeOps()
records = []
with torch.inference_mode(), vendor_math():
    for outputs, inputs in ((35, 96), (24, 20480)):
        weight = torch.randn(outputs, inputs, device="cuda", dtype=torch.float32) * 0.01
        x = torch.randn(7, inputs, device="cuda", dtype=torch.float32)
        actual = ops.f32_linear(x, weight)
        reference = (x.cpu().double() @ weight.cpu().double().T).float()
        error = actual.cpu() - reference
        nmse = float(error.square().sum() / reference.square().sum())
        assert nmse < 1e-10
        by_row = torch.cat([ops.f32_linear(row.unsqueeze(0), weight) for row in x])
        assert torch.equal(actual, by_row)

        def measure(call):
            for _ in range(3):
                call()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            a.record()
            for _ in range(20):
                call()
            b.record()
            b.synchronize()
            return a.elapsed_time(b) / 20

        for batch in (1, 7):
            native = measure(lambda: ops.f32_linear(x[:batch].contiguous(), weight))
            vendor = measure(lambda: torch.nn.functional.linear(x[:batch], weight))
            records.append(
                dict(
                    outputs=outputs,
                    inputs=inputs,
                    rows=batch,
                    native_ms=native,
                    vendor_ms=vendor,
                    speedup=vendor / native,
                    float64_oracle_nmse=nmse,
                    batch_replay_exact=True,
                )
            )
    print(
        json.dumps(
            dict(
                status="PASS",
                records=records,
                scope="F32 operands remain F32; isolated projection with fixed reduction order, not full-model quality",
            ),
            indent=2,
        )
    )
