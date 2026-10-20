"""Real router weights: bounded fixed-F32 projection and local routing replay.

No model/KV load. Random BF16-representable activations are not a model-quality
distribution. Native summation differs; within the new mode, row replay is exact.
"""

import argparse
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
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(status="setup", scope=__doc__, cases=[])


class Projection(torch.nn.Module):
    def __init__(self, op, weight):
        super().__init__()
        self.op, self.weight = op, weight

    def forward(self, x):
        return self.op.linear(x.contiguous(), self.weight)


try:
    with torch.inference_mode():
        op = FixedF32Projection()
        for layer in (0, 20, 39):
            prefix = f"layers.{layer}.ffn.gate"
            w = checkpoint.tensor(prefix + ".weight", max_bytes=8 << 20)
            bias = checkpoint.tensor(prefix + ".bias", max_bytes=1 << 20)
            bias_vl = checkpoint.tensor(prefix + ".bias_vl", max_bytes=1 << 20)
            base = SimpleNamespace(
                weight=w,
                bias=bias,
                bias_vl=bias_vl,
                topk=6,
                score_func="sqrtsoftplus",
                gate_temp=1.0,
                norm_topk_prob=True,
                route_scale=1.5,
            )
            native = NativeGate(base)
            candidate = NativeGate(base)
            candidate.projection = Projection(op, w)
            for rows in (1, 5, 129, 2048):
                x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16).float()
                mask = torch.arange(rows, device="cuda") % 2 == 0
                scores = op.linear(x, w)
                reference = native.projection(x)
                nmse = float(
                    (scores - reference).square().sum()
                    / reference.square().sum().clamp_min(1e-30)
                )
                assert nmse < 1e-8
                old_weights, old_ids = native(x, mask)
                weights, ids = candidate(x, mask)
                replay = [
                    candidate(x[i : i + 1], mask[i : i + 1])
                    for i in range(min(5, rows))
                ]
                assert torch.equal(torch.cat([v[0] for v in replay]), weights[:5])
                assert torch.equal(torch.cat([v[1] for v in replay]), ids[:5])
                torch.cuda.synchronize()
                case = dict(
                    layer=layer,
                    rows=rows,
                    projection_nmse=nmse,
                    top6_exact_rows=int((ids == old_ids).all(-1).sum()),
                    row_replay_exact=True,
                    weight_max_abs_error=float((weights - old_weights).abs().max()),
                )
                report["cases"].append(case)
                print(json.dumps(case), flush=True)
        # Warm BLAS first, then compare actual allocator delta with admitted
        # scratch plus returned output; vendor/driver allocations are separate.
        x = torch.randn(8192, 5120, device="cuda", dtype=torch.bfloat16).float()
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
            FixedF32Projection(workspace=0).linear(x, w)
        except MemoryError:
            pass
        else:
            raise AssertionError("zero scratch admitted")
        assert torch.cuda.memory_allocated() == before
        try:
            op.linear(x.to(torch.bfloat16), w)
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
