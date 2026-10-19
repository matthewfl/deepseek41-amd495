"""Native BF16/F32 arithmetic and released grouped/head storage checks."""

import argparse
import json
import torch
import torch.nn.functional as F
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import Bf16Dense, Bf16Head, GroupedOutputProjection
from ds41_native import NativeOps
from ds41_official_kernels import act_quant

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
ops = NativeOps()
# Exact binary-fraction fixtures exercise all four dtype pairs and K tail.
w = ((torch.arange(35 * 129, device="cuda").reshape(35, 129) % 23 - 11) / 16).to(
    torch.bfloat16
)
x = ((torch.arange(3 * 129, device="cuda").reshape(3, 129) % 31 - 15) / 16).to(
    torch.bfloat16
)
cases = []
for input_dtype in (torch.bfloat16, torch.float32):
    for output_dtype in (torch.bfloat16, torch.float32):
        value = x.to(input_dtype)
        actual = ops.bf16_linear(value, w, output_dtype=output_dtype)
        reference = F.linear(value.float(), w.float()).to(output_dtype)
        assert torch.equal(actual, reference)
        cases.append(
            {
                "input": str(input_dtype),
                "output": str(output_dtype),
                "exact_values": actual.numel(),
            }
        )
checkpoint = NativeCheckpoint(a.catalog)
# Sample the first 4,096 released head rows instead of allocating full vocab.
head_rows = 4096
inputs = 5120
part = checkpoint.read("head.weight", 0, head_rows * inputs * 2)
head_weight = part.tensor(device="cuda").reshape(head_rows, inputs)
head = Bf16Head(head_weight)
torch.manual_seed(495)
head_cases = []
for input_dtype in (torch.bfloat16, torch.float32):
    value = torch.randn((3, 1, inputs), device="cuda", dtype=torch.float32).to(
        input_dtype
    )
    actual = head(value)
    reference = F.linear(value[:, -1].float(), head_weight.float())
    error = actual - reference
    nmse = float(error.square().sum() / reference.square().sum().clamp_min(1e-30))
    assert torch.isfinite(actual).all() and nmse < 1e-10, (
        nmse,
        float(error.abs().max()),
    )
    head_cases.append(
        {
            "input": str(input_dtype),
            "values": actual.numel(),
            "nmse": nmse,
            "max_abs_error": float(error.abs().max()),
        }
    )
    assert head.weight.dtype == torch.bfloat16 and actual.dtype == torch.float32
# Actual grouped output projection, compared with the original BF16 expansion
# and grouped einsum using F32 accumulation. Expansion exists only in oracle.
dense = checkpoint.linear("layers.0.attn.wo_a", max_bytes=40 << 20)
grouped = GroupedOutputProjection(dense, 8)
value = torch.randn((1, 3, 8, 4096), device="cuda", dtype=torch.bfloat16)
actual = grouped(value)
rounded = value.clone()
act_quant(rounded, 32, "ue8m0", torch.float8_e8m0fnu, True)
codes = dense.scale.view(torch.uint8)
assert int(codes.min()) >= 3 and int(codes.max()) <= 246
scales = torch.ldexp(torch.ones_like(codes, dtype=torch.float32), codes.int() - 127)
expanded = (
    (
        dense.weight.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)).float()
        * scales[:, None, :, None]
    )
    .flatten(2, 3)
    .flatten(0, 1)
)
expanded_bf16 = expanded.bfloat16()
assert torch.equal(
    expanded, expanded_bf16.float()
), "source weight expansion not exact in BF16"
reference = torch.einsum(
    "bsgd,grd->bsgr", rounded, expanded_bf16.reshape(8, 1024, 4096)
)
error = actual.float() - reference.float()
nmse = float(error.square().sum() / reference.float().square().sum().clamp_min(1e-30))
assert torch.isfinite(actual.float()).all() and nmse < 1e-6, (
    nmse,
    float(error.abs().max()),
)
result = {
    "status": "PASS",
    "source_identity": checkpoint.metadata["source_identity"],
    "dtype_tail_fixtures": cases,
    "sampled_head_rows": head_rows,
    "head_native_payload_bytes": head.native_payload_bytes,
    "head_cases": head_cases,
    "grouped_projection_native_payload_bytes": grouped.native_payload_bytes,
    "grouped_outputs": actual.numel(),
    "grouped_bf16_exact": int(
        (actual.view(torch.int16) == reference.view(torch.int16)).sum()
    ),
    "grouped_nmse": nmse,
    "grouped_max_abs_error": float(error.abs().max()),
    "weight_scale_code_range": [int(codes.min()), int(codes.max())],
    "scope": "Native storage, F32 accumulation/output and released sampled head/grouped projection vs strict F32 reference; no full-vocab quality or model TPS claim",
}
checkpoint.close()
print(json.dumps(result, indent=2))
