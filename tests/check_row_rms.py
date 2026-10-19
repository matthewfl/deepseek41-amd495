"""Fixed per-row RMS statistics: dtype preservation and batch invariance."""

import json
import torch
from ds41_native import NativeOps
from ds41_vendor import vendor_math

ops = NativeOps()
torch.manual_seed(495256)
records = []
with torch.inference_mode(), vendor_math():
    for width in (96, 1280, 5120, 20480):
        for dtype in (torch.bfloat16, torch.float32):
            for weight_dtype in (torch.bfloat16, torch.float32):
                x = torch.randn(7, width, device="cuda", dtype=dtype)
                x[0].zero_()
                weight = (torch.randn(width, device="cuda") * 0.2 + 1).to(weight_dtype)
                got = ops.rms(x, weight, 1e-6)
                cpu = x.cpu().double()
                w = weight.cpu().double()
                expected = (
                    cpu * torch.rsqrt(cpu.square().mean(-1, keepdim=True) + 1e-6) * w
                ).to(dtype)
                error = got.cpu().float() - expected.float()
                nmse = float(error.square().sum() / expected.float().square().sum())
                assert nmse < (1e-6 if dtype == torch.bfloat16 else 1e-10)
                assert got.dtype == dtype
                repeated = torch.cat(
                    [ops.rms(row.unsqueeze(0), weight, 1e-6) for row in x]
                )
                assert torch.equal(got, repeated)
                stats = ops.row_rsqrt(x.float(), 1e-6)
                ref_stats = torch.rsqrt(
                    cpu.square().mean(-1, keepdim=True) + 1e-6
                ).float()
                assert torch.allclose(stats.cpu(), ref_stats, rtol=1e-6, atol=0)
                assert torch.equal(
                    stats,
                    torch.cat(
                        [ops.row_rsqrt(row.unsqueeze(0).float(), 1e-6) for row in x]
                    ),
                )
                records.append(
                    dict(
                        width=width,
                        input_dtype=str(dtype),
                        weight_dtype=str(weight_dtype),
                        float64_oracle_nmse=nmse,
                        batch_exact=True,
                        statistics_batch_exact=True,
                    )
                )
    print(
        json.dumps(
            dict(
                status="PASS",
                records=records,
                scope="Native F32 reduction with source BF16/F32 dtypes preserved; no full-model quality claim",
            ),
            indent=2,
        )
    )
