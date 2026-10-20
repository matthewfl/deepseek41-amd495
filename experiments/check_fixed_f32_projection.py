"""Real router weights: bounded fixed-F32 projection and local routing replay.

No model/KV load. Random BF16-representable activations are not a model-quality
distribution. Native summation differs; within the new mode, row replay is exact.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import NativeGate
from ds41_f32_projection import FixedF32Projection

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--mode", choices=("f32", "bf16_triton"), default="f32")
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(status="setup", scope=__doc__, mode=a.mode, cases=[])


try:
    with torch.inference_mode():
        op = FixedF32Projection(mode=a.mode)
        cfg = json.loads(
            (
                Path(checkpoint.metadata["source_root"]) / "inference/config.json"
            ).read_text()
        )
        layouts = (
            [("mtp", i) for i in range(3)] if a.mode == "bf16_triton" else []
        ) + [("layers", i) for i in (0, 20, 39)]
        for family, layer in layouts:
            prefix = f"{family}.{layer}.ffn.gate"
            w = checkpoint.tensor(prefix + ".weight", max_bytes=8 << 20)
            bias = checkpoint.tensor(prefix + ".bias", max_bytes=1 << 20)
            bias_vl = (
                checkpoint.tensor(prefix + ".bias_vl", max_bytes=1 << 20)
                if prefix + ".bias_vl" in checkpoint.tensors
                else None
            )
            base = SimpleNamespace(
                weight=w,
                bias=bias,
                bias_vl=bias_vl,
                topk=(
                    cfg["dspark_n_activated_experts"]
                    if family == "mtp"
                    else cfg["n_activated_experts"]
                ),
                score_func=cfg["score_func"],
                gate_temp=cfg.get("gate_temp", 1.0),
                norm_topk_prob=cfg.get("norm_topk_prob", True),
                route_scale=cfg["route_scale"],
            )
            native = NativeGate(base)
            candidate = NativeGate(base, fixed_projection=op)
            for rows in (1, 5, 129, 2048):
                x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16).to(
                    op.input_dtype
                )
                mask = torch.arange(rows, device="cuda") % 2 == 0
                scores = op.linear(x, w)
                reference = native.projection(x.float())
                nmse = float(
                    (scores - reference).square().sum()
                    / reference.square().sum().clamp_min(1e-30)
                )
                assert nmse < 1e-8
                old_weights, old_ids = native(x, mask)
                weights, ids = candidate(x, mask)
                replay_rows = sorted(
                    {
                        i
                        for i in (
                            0,
                            1,
                            2,
                            3,
                            4,
                            15,
                            16,
                            31,
                            32,
                            63,
                            64,
                            127,
                            128,
                            rows - 1,
                        )
                        if i < rows
                    }
                )
                replay = [candidate(x[i : i + 1], mask[i : i + 1]) for i in replay_rows]
                assert torch.equal(
                    torch.cat([v[0] for v in replay]), weights[replay_rows]
                )
                assert torch.equal(torch.cat([v[1] for v in replay]), ids[replay_rows])
                matched = (ids == old_ids).all(-1)
                torch.cuda.synchronize()
                case = dict(
                    layer=layer,
                    family=family,
                    topk=base.topk,
                    rows=rows,
                    projection_nmse=nmse,
                    topk_exact_rows=int((ids == old_ids).all(-1).sum()),
                    row_replay_exact=True,
                    replay_rows=replay_rows,
                    weight_max_abs_error=float((weights - old_weights).abs().max()),
                    matched_route_weight_max_abs_error=(
                        float((weights[matched] - old_weights[matched]).abs().max())
                        if bool(matched.any())
                        else None
                    ),
                )
                report["cases"].append(case)
                print(json.dumps(case), flush=True)
        # Warm BLAS first, then compare actual allocator delta with admitted
        # scratch plus returned output; vendor/driver allocations are separate.
        x = torch.randn(8192, 5120, device="cuda", dtype=torch.bfloat16).to(
            op.input_dtype
        )
        op.linear(x, w)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        output = op.linear(x, w)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - initial
        charge = (
            op.stats()["peak_workspace_bytes"] + output.numel() * output.element_size()
        )
        assert peak <= charge + 4096, (peak, charge)
        samples = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.monotonic()
            output = op.linear(x, w)
            torch.cuda.synchronize()
            samples.append(time.monotonic() - start)
        report["real_weight_timing"] = dict(
            layer=39,
            rows=8192,
            median_wall_ms=statistics.median(samples) * 1000,
            torch_peak_delta_bytes=peak,
            planned_scratch_plus_output_bytes=charge,
        )
        before = torch.cuda.memory_allocated()
        try:
            FixedF32Projection(workspace=0, mode=a.mode).linear(x, w)
        except MemoryError:
            pass
        else:
            raise AssertionError("zero scratch admitted")
        assert torch.cuda.memory_allocated() == before
        try:
            op.linear(
                x.to(
                    torch.bfloat16 if op.input_dtype == torch.float32 else torch.float32
                ),
                w,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("activation downcast accepted")
        with torch.cuda.stream(torch.cuda.Stream()):
            try:
                op.linear(x, w)
            except RuntimeError:
                pass
            else:
                raise AssertionError("foreign stream accepted")
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                op.linear(x, w)
            except RuntimeError:
                pass
            else:
                raise AssertionError("changed precision accepted")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        capture_path = Path("cache/gate36-replay-case.pt")
        captured = torch.load(capture_path, map_location="cpu", weights_only=True)
        assert captured["source_identity"] == checkpoint.metadata["source_identity"]
        actual_base = SimpleNamespace(**vars(base))
        for field in ("weight", "bias", "bias_vl"):
            setattr(
                actual_base,
                field,
                checkpoint.tensor("layers.36.ffn.gate." + field, max_bytes=8 << 20),
            )
        old_gate = NativeGate(actual_base)
        new_gate = NativeGate(actual_base, fixed_projection=op)
        report["captured_inputs"] = dict(
            path=str(capture_path),
            sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest(),
            cases=[],
        )
        for i, cap in enumerate(captured["captures"]):
            values = cap["x"].cuda()
            assert values.dtype == torch.bfloat16
            oldw, oldids = old_gate(values)
            neww, newids = new_gate(values)
            single = [new_gate(values[j : j + 1]) for j in range(len(values))]
            assert torch.equal(torch.cat([v[0] for v in single]), neww)
            assert torch.equal(torch.cat([v[1] for v in single]), newids)
            report["captured_inputs"]["cases"].append(
                dict(
                    index=i,
                    input_dtype=str(values.dtype),
                    rows=len(values),
                    topk_exact_rows=int((newids == oldids).all(-1).sum()),
                    row_replay_exact=True,
                )
            )
        report.update(
            status="component_pass",
            source_identity=checkpoint.metadata["source_identity"],
            operator=op.stats(),
            zero_budget_rejected_before_allocation=True,
            wrong_dtype_stream_and_precision_rejected=True,
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    checkpoint.close()
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
