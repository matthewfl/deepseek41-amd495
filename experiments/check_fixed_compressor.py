"""Real compressor weights with random inputs; state/operator checks, not model quality."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import torch
import ds41_official_kernels as kernels
from ds41_checkpoint import NativeCheckpoint
from ds41_native import NativeOps
from ds41_compressor import FixedCompressor
from ds41_dense import Bf16Dense, NativeRMSNorm
from ds41_f32_projection import FixedF32Projection

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
c = NativeCheckpoint("cache/official-1017.sqlite")
try:
    root = Path(c.metadata["source_root"]) / "inference"
    sys.path.insert(0, str(root))
    sys.modules["kernel"] = kernels
    spec = importlib.util.spec_from_file_location(
        "fixed_compressor_source", root / "model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    with torch.inference_mode(), torch.device("cuda"):
        ops = NativeOps()
        weights = {}
        norms = {}
        for ratio, layer in ((1, 20), (2, 2)):
            weights[ratio] = {
                name: c.tensor(
                    f"layers.{layer}.attn.compressor.{name}.weight", max_bytes=64 << 20
                )
                for name in (("wkv",) if ratio == 1 else ("wkv", "wgate"))
            }
            norms[ratio] = c.tensor(
                f"layers.{layer}.attn.compressor.norm.weight", max_bytes=1 << 20
            )
        op = FixedF32Projection(mode="bf16_triton")
        op.prepare([w for matrices in weights.values() for w in matrices.values()])

        def make(ratio):
            base = m.Compressor(
                m.ModelArgs(
                    dim=5120, head_dim=512, compress_ratios=(ratio,), max_batch_size=2
                ),
                0,
            )
            for name, w in weights[ratio].items():
                setattr(
                    base,
                    name,
                    Bf16Dense(
                        w,
                        output_dtype=torch.bfloat16 if ratio == 1 else torch.float32,
                        ops=ops,
                    ),
                )
            base.norm = NativeRMSNorm(NS(weight=norms[ratio], eps=1e-20), ops=ops)
            return base

        for ratio, batch, rows in (
            (1, 1, 1),
            (1, 2, 5),
            (1, 1, 129),
            (2, 1, 1),
            (2, 1, 3),
            (2, 2, 5),
            (2, 1, 129),
            (2, 1, 8192),
        ):
            original = make(ratio)
            base = make(ratio)
            candidate = FixedCompressor(base, op)
            x = torch.randn(batch, rows, 5120, dtype=torch.bfloat16) * 0.1
            expected = original(x, 0)
            actual = candidate(x, 0)
            record = dict(
                ratio=ratio, batch=batch, rows=rows, none_output=actual is None
            )
            assert (actual is None) == (expected is None)
            if actual is not None:
                assert torch.isfinite(actual).all()
                d = actual.float() - expected.float()
                record["nmse_vs_native"] = float(
                    d.square().sum() / expected.float().square().sum().clamp_min(1e-30)
                )
                assert record["nmse_vs_native"] < 1e-5, record
                old_qat,new_qat=expected.clone(),actual.clone()
                frequencies=m.precompute_freqs_cis(64,rows+2,0,10000,1,32,1)[::ratio][:actual.shape[1]]
                for value in (old_qat,new_qat):
                    m.apply_rotary_emb(value[...,-64:],frequencies)
                    kernels.fp4_act_quant(value,16,True,scale_dtype=torch.float8_e4m3fn)
                difference=new_qat.float()-old_qat.float()
                record["qat_changed_values"]=int((new_qat!=old_qat).sum())
                record["qat_values"]=new_qat.numel()
                record["qat_nmse_vs_native"]=float(difference.square().sum()/old_qat.float().square().sum().clamp_min(1e-30))
            if rows <= 129:
                seq_base = make(ratio)
                seq = FixedCompressor(seq_base, op)
                outputs = []
                for i in range(rows):
                    y = seq(x[:, i : i + 1], i)
                    if y is not None:
                        outputs.append(y)
                merged = torch.cat(outputs, 1) if outputs else None
                assert (merged is None) == (actual is None)
                if actual is not None:
                    assert torch.equal(actual, merged), (
                        "batch replay",
                        ratio,
                        batch,
                        rows,
                    )
                if ratio > 1 and rows % ratio:
                    rem = rows % ratio
                    assert torch.equal(
                        base.kv_state[:batch, :rem], seq_base.kv_state[:batch, :rem]
                    )
                    assert torch.equal(
                        base.score_state[:batch, :rem],
                        seq_base.score_state[:batch, :rem],
                    )
                    extra = torch.randn(batch, 1, 5120, dtype=torch.bfloat16) * 0.1
                    snapshot = [base.kv_state.clone(), base.score_state.clone()]
                    one = candidate(extra, rows)
                    two = seq(extra, rows)
                    assert (
                        torch.equal(one, two)
                        and torch.equal(base.kv_state, seq_base.kv_state)
                        and torch.equal(base.score_state, seq_base.score_state)
                    )
                    base.kv_state.copy_(snapshot[0])
                    base.score_state.copy_(snapshot[1])
                    again = candidate(extra, rows)
                    assert torch.equal(one, again)
                    record["partial_group_continuation_and_restore_exact"] = True
                record["candidate_batch_replay_exact"] = True
            try:
                candidate(x.float(), 0)
            except ValueError:
                pass
            else:
                raise AssertionError("genuine F32 input accepted")
            report["cases"].append(record)
            save()
            print(json.dumps(record), flush=True)
        report.update(status="PASS", projection_identity=op.identity)
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    c.close()
    save()
