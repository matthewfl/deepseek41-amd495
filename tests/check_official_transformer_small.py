"""Compositional official-model check; small random weights, not model quality/TPS."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import torch
from ds41_contexts import ContextBank
import ds41_official_kernels

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--compression", type=int, choices=(0, 1, 2), default=0)
a = p.parse_args()
sys.path.insert(0, str(a.checkpoint / "inference"))
sys.modules["kernel"] = ds41_official_kernels
spec = importlib.util.spec_from_file_location(
    "ds41_official_small", a.checkpoint / "inference/model.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
args = module.ModelArgs(
    max_batch_size=1,
    max_seq_len=32,
    temperature=0,
    dtype="fp8",
    expert_dtype="fp4",
    vocab_size=128,
    dim=128,
    moe_inter_dim=64,
    n_layers=2,
    n_mtp_layers=0,
    n_heads=4,
    n_routed_experts=4,
    n_activated_experts=2,
    q_lora_rank=64,
    head_dim=32,
    rope_head_dim=32,
    o_groups=2,
    o_lora_rank=32,
    window_size=8,
    compress_ratios=(a.compression, a.compression),
    kv_source_layers=(0,) if a.compression else (),
    index_source_layers=(0,) if a.compression else (),
    index_n_heads=4,
    index_head_dim=32,
    index_topk=4,
    hc_mult=2,
    hc_sinkhorn_iters=4,
    swiglu_limit=10,
    dspark_block_size=0,
    dspark_target_layer_ids=(),
)
torch.set_default_device("cuda")
torch.manual_seed(495)
with module.set_dtype(torch.bfloat16), torch.device("cuda"):
    model = module.Transformer(args)
with torch.no_grad():
    for name, param in model.named_parameters():
        if param.dtype == torch.float4_e2m1fn_x2:
            param.view(torch.uint8).copy_(
                torch.randint(0, 256, param.shape, dtype=torch.uint8, device="cuda")
            )
        elif param.dtype == torch.float8_e8m0fnu:
            param.view(torch.uint8).fill_(122)
        elif param.dtype == torch.float8_e4m3fn:
            param.copy_(
                (torch.randn(param.shape, device="cuda", dtype=torch.float32) * 0.2).to(
                    param.dtype
                )
            )
        elif "norm.weight" in name:
            param.fill_(1)
        elif "hc_" in name:
            param.copy_(
                torch.randn(param.shape, device="cuda", dtype=torch.float32) * 0.05
            )
        else:
            param.copy_(
                torch.randn(param.shape, device="cuda", dtype=torch.float32) * 0.05
            )
    tokens = torch.tensor(
        [[3, 9, 14, 28, 7, 60, 55, 2, 19, 80, 33, 6, 94, 12, 4, 32]], device="cuda"
    )
    # Compare a full causal prefill with a short prefill followed by individual
    # teacher-forced decode calls, including ring wrap. No sampling randomness.
    initial_buffers = {name: buffer.clone() for name, buffer in model.named_buffers()}
    _, prefill_logits, _ = model(tokens)
    for name, buffer in model.named_buffers():
        buffer.copy_(initial_buffers[name])
    module.shared_attn = module.SharedAttentionRuntime()
    model(tokens[:, :3])
    for position in range(3, tokens.shape[1]):
        _, decode_logits, _ = model(tokens[:, position : position + 1], position)
    error = decode_logits.float() - prefill_logits.float()
    nmse = float(
        error.square().sum() / prefill_logits.float().square().sum().clamp_min(1e-30)
    )
    assert torch.isfinite(prefill_logits).all() and torch.isfinite(decode_logits).all()
    assert nmse < 1e-5, (nmse, float(error.abs().max()))
    assert torch.equal(decode_logits.argmax(-1), prefill_logits.argmax(-1))
    # Exact replay through a transaction that crosses both window wrap and
    # compressor groups. These are small random tensors; no released weights load.
    for name, buffer in model.named_buffers():
        buffer.copy_(initial_buffers[name])
    module.shared_attn = module.SharedAttentionRuntime()
    model(tokens[:, :7])
    mutable = {
        "window_kv_cache",
        "compress_kv_cache",
        "k_cache",
        "kv_state",
        "score_state",
        "cache",
    }
    slots = []
    for path, child in model.named_modules():
        for name, value in child._buffers.items():
            if name in mutable and value is not None:
                full = path + "." + name if path else name
                slots.append((child, name, initial_buffers[full]))
    payload = sum(v.numel() * v.element_size() for _, _, v in slots)
    bank = ContextBank(slots, budget=2 * payload)
    bank.contexts[0].position = 7
    checkpoint = bank.save()
    expected = []
    for position in range(7, 10):
        _, scores, _ = model(tokens[:, position : position + 1], position)
        expected.append(scores.cpu())
    bank.restore(checkpoint)
    module.shared_attn = module.SharedAttentionRuntime()
    model(torch.tensor([[99]], device="cuda"), 7)
    model(torch.tensor([[100]], device="cuda"), 8)
    bank.restore(checkpoint)
    module.shared_attn = module.SharedAttentionRuntime()
    for position, reference in zip(range(7, 10), expected):
        _, scores, _ = model(tokens[:, position : position + 1], position)
        assert torch.equal(scores.cpu(), reference), (a.compression, position)
    bank.discard(checkpoint)
    assert bank.stats()["checkpoints"] == 0
    print(
        json.dumps(
            {
                "status": "PASS",
                "official_model_sha256": hashlib.sha256(
                    (a.checkpoint / "inference/model.py").read_bytes()
                ).hexdigest(),
                "layers": 2,
                "compression_ratio": a.compression,
                "experts_per_layer": 4,
                "selected_experts": 2,
                "tokens": 16,
                "window": 8,
                "prefill_vs_decode_nmse": nmse,
                "max_abs_logit_error": float(error.abs().max()),
                "argmax_agrees": True,
                "rollback_exact_vectors": 3,
                "rollback_crossed_window_wrap": True,
                "request_state_bytes": payload,
                "scope": "Small random-weight original Transformer, native FP8/FP4 operations and PyTorch attention/HC; prefill vs teacher-forced decode with ring wrap; no released-model quality, Engram/MTP or throughput claim",
            },
            indent=2,
        )
    )
