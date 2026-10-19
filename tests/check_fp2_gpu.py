"""Real FP2S operator and complete expert: arithmetic, quality and timing."""

import argparse
import json
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps
from ds41_quantize import ExpertQuantizer, Fp2ExpertModule, CODEC

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
torch.manual_seed(541)
torch.backends.cuda.matmul.allow_tf32 = False
ops, quantizer = NativeOps(), ExpertQuantizer()
records = []
for rows, n, k in [(7, 37, 96), (1, 254, 32)]:
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    q, s = ops.quantize(x)
    if n == 254:
        packed = torch.full((n, 1, 10), 0xE4, dtype=torch.uint8)
        metas = torch.tensor(
            list(range(127)) + list(range(128, 255)), dtype=torch.uint8
        )
        packed[:, :, 8] = metas[:, None]
        packed[:, :, 9] = metas.flip(0)[:, None]
    else:
        native = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        scales = torch.randint(123, 129, (n, k // 32), dtype=torch.uint8)
        packed = quantizer.quantize(native, scales)
    decoded = quantizer.decode(packed).cuda()
    activation = q.float() * torch.pow(2.0, s.float() - 127).repeat_interleave(32, -1)
    ref = (activation @ decoded.T).to(torch.bfloat16)
    got = ops.fp2_linear(q, s, packed.cuda())
    err = got.float() - ref.float()
    nmse = float(err.square().sum() / ref.float().square().sum().clamp_min(1e-30))
    assert torch.isfinite(got).all() and nmse < 1e-6, nmse
    records.append(
        dict(
            rows=rows,
            n=n,
            k=k,
            nmse=nmse,
            bf16_exact=int((got.view(torch.int16) == ref.view(torch.int16)).sum()),
            total=got.numel(),
        )
    )
checkpoint = NativeCheckpoint(a.catalog)
try:
    native = {}
    low = {}
    quant_s = []
    for name in ("w1", "w2", "w3"):
        prefix = "layers.0.ffn.experts.0." + name
        w = checkpoint.tensor(prefix + ".weight", device="cpu", max_bytes=16 << 20)
        s = checkpoint.tensor(prefix + ".scale", device="cpu", max_bytes=1 << 20)
        start = time.monotonic()
        low[name] = quantizer.quantize(w, s).cuda()
        quant_s.append(time.monotonic() - start)
        native[name] = (w.cuda(), s.cuda())
    exact = NativeExpertModule(native, ops, checkpoint.metadata["source_identity"])
    approximate = Fp2ExpertModule(low, ops, checkpoint.metadata["source_identity"])
    x = torch.randn((4, 5120), device="cuda", dtype=torch.bfloat16)
    route = torch.tensor(
        [[0.1], [0.3], [1.0], [1.5]], device="cuda", dtype=torch.float32
    )
    ref = exact(x, route).float()
    got = approximate(x, route).float()
    assert torch.isfinite(got).all()
    nmse = float((got - ref).square().sum() / ref.square().sum().clamp_min(1e-30))
    cosine = float(
        torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    )

    def measure(module):
        inp = x[:1].contiguous()
        routing = route[:1].contiguous()
        for _ in range(3):
            module(inp, routing)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(21):
            module(inp, routing)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 21

    native_ms = measure(exact)
    fp2_ms = measure(approximate)
    print(
        json.dumps(
            dict(
                status="PASS",
                codec=CODEC,
                operator_checks=records,
                source_identity=checkpoint.metadata["source_identity"],
                expert="main/0/0",
                quantize_projection_s=quant_s,
                native_payload_bytes=sum(
                    t.numel() * t.element_size()
                    for pair in native.values()
                    for t in pair
                ),
                fp2_payload_bytes=sum(t.numel() for t in low.values()),
                expert_local_output_nmse=nmse,
                expert_local_cosine=cosine,
                native_ms=native_ms,
                fp2_ms=fp2_ms,
                scope="Real single-expert approximation diagnostic on random inputs; PASS covers codec/operator execution, NOT acceptable model quality, speedup, adaptive publication or full-model equivalence",
            ),
            indent=2,
        )
    )
finally:
    checkpoint.close()
