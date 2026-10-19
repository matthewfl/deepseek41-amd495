"""Large routed batches must use bounded GEMMs instead of scalar fallback."""

import json
import statistics
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_vendor import TransientFp4Projection
from ds41_dense import Bf16Dense

checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
records = []
try:
    with torch.inference_mode():
        torch.manual_seed(4951017)
        for input_dtype, output_dtype in (
            (torch.bfloat16, torch.bfloat16),
            (torch.float32, torch.float32),
        ):
            weight = torch.randn(37, 64, device="cuda", dtype=torch.bfloat16)
            value = torch.randn(1, 65553, 64, device="cuda", dtype=input_dtype)
            dense = Bf16Dense(weight, output_dtype=output_dtype)
            actual = dense(value)
            positions = torch.tensor([0, 65534, 65535, 65552], device="cuda")
            expected = dense.ops.bf16_linear(
                value[0, positions].contiguous(), weight, output_dtype=output_dtype
            )
            assert (
                torch.equal(actual[0, positions], expected)
                and torch.isfinite(actual).all()
            )
            records.append(
                dict(
                    case="bf16_grid_boundary",
                    rows=65553,
                    input_dtype=str(input_dtype),
                    output_dtype=str(output_dtype),
                    boundary_samples_exact=True,
                )
            )
        data = torch.load(
            "cache/gate36-replay-case.pt", map_location="cpu", weights_only=True
        )
        assert data["source_identity"] == checkpoint.metadata["source_identity"]
        capture = data["captures"][0]
        row, slot = torch.where(capture["indices"] == 76)
        saved = capture["x"][row].cuda()
        routing = capture["weights"][row, slot, None].cuda()
        matrices = {}
        for name in ("w1", "w3", "w2"):
            dense = checkpoint.linear(
                f"layers.36.ffn.experts.76.{name}", max_bytes=64 << 20
            )
            matrices[name] = (dense.weight, dense.scale)
        config = json.loads(
            (
                Path(checkpoint.metadata["source_root"]) / "inference/config.json"
            ).read_text()
        )
        module = NativeExpertModule(
            matrices,
            checkpoint._native_ops,
            data["source_identity"],
            limit=config["swiglu_limit"],
        )
        baseline = module(saved, routing)
        executor = TransientFp4Projection(512 << 20, grouped=False)
        for count in (8192, 16384):
            ix = torch.arange(count, device="cuda") % len(saved)
            x, route = saved[ix], routing[ix]
            before = executor.fallbacks
            for name in matrices:
                getattr(module, name).transient_fp4 = executor
            actual = module(x, route)
            torch.cuda.synchronize()
            teacher = baseline[ix]
            delta = actual.float() - teacher.float()
            nmse = float(
                delta.square().sum() / teacher.float().square().sum().clamp_min(1e-30)
            )
            assert nmse < 1e-5 and executor.fallbacks == before
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                module(x, route)
                torch.cuda.synchronize()
                times.append(time.monotonic() - start)
            record = dict(
                case="hot_expert",
                rows=count,
                nmse=nmse,
                seconds=statistics.median(times),
                stats=executor.stats(),
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            if count == 8192:
                for name in matrices:
                    getattr(module, name).transient_fp4 = None
                torch.cuda.synchronize()
                start = time.monotonic()
                native = module(x, route)
                torch.cuda.synchronize()
                native_seconds = time.monotonic() - start
                assert torch.equal(native, teacher)
                record["native_fallback_seconds"] = native_seconds
                record["native_fallback_speedup"] = native_seconds / record["seconds"]
                print(
                    json.dumps(
                        dict(
                            case="native_fallback_comparison",
                            rows=count,
                            seconds=native_seconds,
                            speedup=record["native_fallback_speedup"],
                            native_exact=True,
                        )
                    ),
                    flush=True,
                )
        Path("records/hot-expert-chunks.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
finally:
    checkpoint.close()
