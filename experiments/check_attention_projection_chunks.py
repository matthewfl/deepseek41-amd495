"""Real native FP8 attention projections: distinguish GEMM batch shape from query tiling."""

import json
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import GroupedOutputProjection
from ds41_vendor import DenseVendorCache

torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
checkpoint.set_native_linear_kernel("fp4_integer_fp8_vector")
rows = []
try:
    for layer in (0, 20, 39):
        for name in ("wq_b", "wo_a", "wo_b"):
            prefix = f"layers.{layer}.attn.{name}"
            dense = checkpoint.linear(prefix, max_bytes=512 << 20)
            cache = DenseVendorCache(
                1 << 30, chunk_rows=2048, workspace_bytes=512 << 20
            )
            dense.vendor_cache = cache
            groups = 8 if name == "wo_a" else 1
            projection = GroupedOutputProjection(dense, groups) if groups > 1 else dense
            shape = (
                (1, 128, groups, dense.weight.shape[1])
                if groups > 1
                else (1, 128, dense.weight.shape[1])
            )
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1

            def run(chunk):
                return torch.cat(
                    [
                        projection(x[:, first : first + chunk])
                        for first in range(0, 128, chunk)
                    ],
                    1,
                )

            with torch.inference_mode():
                full = run(128)
                repeat = run(128)
                tiled = run(64)
                cache.chunk_rows = 64
                aligned_full = run(128)
                aligned_tiled = run(64)

                def error(a, b):
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    return dict(
                        exact_values=int((a == b).sum()),
                        values=a.numel(),
                        max_abs_error=float((a.float() - b.float()).abs().max()),
                        nmse=float(
                            (a.float() - b.float()).square().sum()
                            / a.float().square().sum().clamp_min(1e-30)
                        ),
                    )

                record = dict(
                    layer=layer,
                    projection=name,
                    shape=shape,
                    repeat=error(full, repeat),
                    mismatched_gemm_rows=error(full, tiled),
                    aligned_gemm_rows=error(aligned_full, aligned_tiled),
                    cache=cache.stats(),
                )
                rows.append(record)
                print(json.dumps(record), flush=True)
                assert torch.equal(full, repeat)
                assert torch.equal(aligned_full, aligned_tiled)
            cache.set_budget(0)
            dense.vendor_cache = None
            del (
                projection,
                dense,
                x,
                full,
                repeat,
                tiled,
                aligned_full,
                aligned_tiled,
                cache,
            )
    Path("records/attention-projection-chunks.json").write_text(
        json.dumps(
            dict(
                scope="same real native FP8 weights/random BF16 inputs; projection geometry only, not full-model quality",
                status="pass",
                cases=rows,
            ),
            indent=2,
        )
        + "\n"
    )
finally:
    checkpoint.close()
