"""Actual expert and routed BF16 inputs: transient vendor full-FFN fidelity."""

import argparse
import json
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps
from ds41_vendor import vendor_linear, vendor_math, TransientFp4Projection

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--case", required=True)
p.add_argument("--bounded", action="store_true")
p.add_argument("--oracle", action="store_true")
p.add_argument("--grouped", action="store_true")
p.add_argument("--native-reduction", action="store_true")
p.add_argument("--double", action="store_true")
p.add_argument("--rows", type=int, nargs="*", default=[])
p.add_argument("--pack", action="store_true")
a = p.parse_args()
if a.pack and (not a.grouped or a.bounded):
    p.error("packing probe requires standalone grouped mode")
if a.double and (a.grouped or a.bounded):
    p.error("double prototype has separate workspace")
if any(rows < 1 for rows in a.rows):
    p.error("row counts must be positive")
if a.native_reduction and not a.grouped:
    p.error("native reduction requires grouped mode")
data = torch.load(a.case, map_location="cpu", weights_only=True)
checkpoint = NativeCheckpoint(a.catalog)
ops = NativeOps()
try:
    assert checkpoint.metadata["source_identity"] == data["source_identity"]
    captured = data["captures"][0]
    ids, counts = captured["indices"].flatten().unique(return_counts=True)
    expert = int(ids[counts.argmax()])
    row, slot = torch.where(captured["indices"] == expert)
    x = captured["x"][row].cuda()
    routing = captured["weights"][row, slot, None].cuda()
    matrices = {}
    for name in ("w1", "w3", "w2"):
        dense = checkpoint.linear(
            f'layers.{data["layer"]}.ffn.experts.{expert}.{name}', max_bytes=64 << 20
        )
        matrices[name] = (dense.weight, dense.scale)
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    reference = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )
    candidate = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )

    executor = (
        TransientFp4Projection((128 if a.grouped else 32) << 20, grouped=a.grouped)
        if a.bounded
        else None
    )

    def projection(dense, value):
        if executor is not None:
            output = executor.linear(dense, value)
            if output is not None:
                return output
            values, scales = ops.quantize(value.contiguous())
            return ops.linear(values, scales, dense.weight, dense.scale, bits=4)
        n, packed_k = dense.weight.shape
        k = packed_k * 2
        weight = ops.expand_fp4_bf16(dense.weight, dense.scale, max_bytes=32 << 20)
        if weight is None:
            raise RuntimeError("actual expert expansion rejected")
        values, scales = ops.quantize(value.contiguous())
        factor = torch.ldexp(
            torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
        )
        activation = (
            (values.float().reshape(-1, k // 32, 32) * factor.reshape(-1, k // 32, 1))
            .reshape_as(value)
            .to(torch.bfloat16)
        )
        if a.double:
            return (activation.double() @ weight.double().T).to(torch.bfloat16)
        if a.grouped:
            grouped_x = activation.reshape(-1, k // 32, 32).transpose(0, 1)
            grouped_w = weight.reshape(n, k // 32, 32).permute(1, 2, 0)
            if a.pack:
                grouped_x, grouped_w = grouped_x.contiguous(), grouped_w.contiguous()
            partials = torch.bmm(grouped_x, grouped_w, out_dtype=torch.float32)
            if a.native_reduction:
                return ops.ordered_groups(partials).reshape(*value.shape[:-1], n)
            combined = torch.zeros_like(partials[0])
            for block in partials.unbind(0):
                combined = combined + block
            return combined.to(torch.bfloat16).reshape(*value.shape[:-1], n)
        return vendor_linear(activation, weight)

    for name in matrices:
        dense = getattr(candidate, name)
        dense.forward = lambda value, dense=dense: projection(dense, value)

    def measure(call):
        call()
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        return (time.monotonic() - started) / 5

    records = []
    with torch.inference_mode(), vendor_math():
        for rows in sorted(set((1, x.shape[0], *a.rows))):
            repeats = (rows + x.shape[0] - 1) // x.shape[0]
            inputs = x.repeat(repeats, 1)[:rows].contiguous()
            weights = routing.repeat(repeats, 1)[:rows].contiguous()
            expected = reference(inputs, weights)
            actual = candidate(inputs, weights)
            replay = candidate(inputs, weights)
            error = actual.float() - expected.float()
            nmse = float(
                error.square().sum() / expected.float().square().sum().clamp_min(1e-30)
            )
            records.append(
                dict(
                    rows=rows,
                    nmse=nmse,
                    max_abs=float(error.abs().max()),
                    replay_exact=torch.equal(actual, replay),
                    native_seconds=measure(lambda: reference(inputs, weights)),
                    vendor_seconds=measure(lambda: candidate(inputs, weights)),
                )
            )
    oracle_records = []
    if a.oracle:
        torch.set_num_threads(32)
        with torch.inference_mode():
            hidden = reference.calibration_hidden(x, routing)
            for name, inputs in (("w1", x), ("w3", x), ("w2", hidden)):
                dense = getattr(reference, name)
                n, packed_k = dense.weight.shape
                k = packed_k * 2
                values, scales = ops.quantize(inputs.contiguous())
                factors = torch.ldexp(
                    torch.ones(scales.shape, dtype=torch.float64),
                    scales.cpu().int() - 127,
                )
                decoded_x = (
                    values.cpu().double().reshape(-1, k // 32, 32)
                    * factors.unsqueeze(-1)
                ).flatten(1)
                decoded_w = (
                    ops.expand_fp4_bf16(dense.weight, dense.scale, max_bytes=32 << 20)
                    .cpu()
                    .double()
                )
                oracle = (decoded_x @ decoded_w.T).to(torch.bfloat16).cuda()
                native = dense(inputs)
                vendor = projection(getattr(candidate, name), inputs)
                row = dict(projection=name, elements=oracle.numel())
                for label, value in (("native", native), ("vendor", vendor)):
                    error = value.double() - oracle.double()
                    row[label + "_different_elements"] = int((value != oracle).sum())
                    row[label + "_nmse"] = float(
                        error.square().sum()
                        / oracle.double().square().sum().clamp_min(1e-30)
                    )
                oracle_records.append(row)
    valid = all(r["nmse"] < 0.001 and r["replay_exact"] for r in records)
    print(
        json.dumps(
            dict(
                status="PASS" if valid else "FIDELITY_FAIL",
                layer=data["layer"],
                expert=expert,
                captured_rows=x.shape[0],
                float64_projection_oracle=oracle_records,
                grouped_prototype=a.grouped,
                packed_prototype=a.pack,
                native_reduction=a.native_reduction or (a.bounded and a.grouped),
                additional_rows_repeat_captured_inputs=bool(a.rows),
                double_prototype=a.double,
                bounded_projection=None if executor is None else executor.stats(),
                records=records,
                source_identity=data["source_identity"],
                scope="One actual expert, actual routed inputs; per-projection BF16 expansion cap32MiB, no runtime workspace/admission integration or model quality claim",
            ),
            indent=2,
        ),
        flush=True,
    )
    assert valid, "real expert fidelity screen failed"
finally:
    checkpoint.close()
