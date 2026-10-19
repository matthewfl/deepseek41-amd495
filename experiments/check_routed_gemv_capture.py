"""Fused selected GEMV on real saved expert inputs; not quantization quality."""

import json
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_compact_gguf import CompactHeader
from ds41_gpu_experts import NativeExpertModule
from ds41_quantize import Fp2ExpertModule
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_routed_gemv import RoutedGemv

torch.set_num_threads(32)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
header = CompactHeader()
records = []
try:
    data = torch.load(
        "cache/gate36-replay-case.pt", map_location="cpu", weights_only=True
    )
    assert data["source_identity"] == checkpoint.metadata["source_identity"]
    capture = data["captures"][0]
    limit = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )["swiglu_limit"]
    ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
    base = RoutedWmma(ops=ops)
    gemv = RoutedGemv(base)
    with torch.inference_mode():
        for expert in (76, 181):
            row, slot = torch.where(capture["indices"] == expert)
            x = capture["x"][row].cuda()
            routing = capture["weights"][row, slot, None].cuda()
            assert len(x) >= 8
            native = {}
            compact = {}
            payload = header.expert(36, expert)
            for name in ("w1", "w3", "w2"):
                dense = checkpoint.linear(
                    f"layers.36.ffn.experts.{expert}.{name}", max_bytes=64 << 20
                )
                native[name] = (dense.weight, dense.scale)
                item = payload[name]
                compact[name] = (
                    torch.frombuffer(bytearray(item["data"]), dtype=torch.uint8)
                    .reshape(item["shape"])
                    .cuda()
                )
            for bits, matrices in ((4, native), (2, compact)):
                if bits == 4:
                    module = NativeExpertModule(
                        matrices, ops, data["source_identity"], limit=limit
                    )
                else:
                    module = Fp2ExpertModule(
                        matrices, ops, data["source_identity"], limit=limit
                    )
                projections = []
                for name in ("w1", "w3", "w2"):
                    if bits == 4:
                        w, s = matrices[name]
                    else:
                        w, s = matrices[name], None
                    projections.append(base.register((w,), (s,), bits=bits))
                expected = module(x, routing)
                actual = torch.cat(
                    [
                        gemv.ffn(
                            (tuple(projections),),
                            x[i : i + 1],
                            routing[i].reshape(1),
                            limit=limit,
                        )
                        for i in range(len(x))
                    ],
                    dim=0,
                )
                torch.cuda.synchronize()
                nmse = float(
                    (actual.float() - expected.float()).square().sum()
                    / expected.float().square().sum()
                )
                record = dict(
                    layer=36,
                    expert=expert,
                    bits=bits,
                    saved_rows=len(x),
                    nmse=nmse,
                    max_abs_error=float(
                        (actual.float() - expected.float()).abs().max()
                    ),
                    exact_values=int((actual == expected).sum()),
                    values=actual.numel(),
                    finite=bool(torch.isfinite(actual).all()),
                )
                print(json.dumps(record), flush=True)
                assert record["finite"] and nmse < 1e-4
                records.append(record)
                Path("records/routed-gemv-capture.json").write_text(
                    json.dumps(
                        dict(
                            source_identity=data["source_identity"],
                            records=records,
                            scope="two actual experts/one saved request; compares fused versus current operator on identical native or compact weights; not compact-vs-native/model quality or TPS",
                        ),
                        indent=2,
                    )
                    + "\n"
                )
finally:
    header.close()
    checkpoint.close()
