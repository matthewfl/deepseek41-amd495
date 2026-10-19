"""Compositional official-model check; small random weights, not model quality/TPS."""

import argparse
import copy
from ds41_model import NativeAttention, attention_chunk
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import torch
import ds41_official_kernels

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--compression", type=int, choices=(0, 1, 2), default=0)
p.add_argument("--two-level-index", action="store_true")
a = p.parse_args()
if a.two_level_index and not a.compression:
    p.error("two-level index requires compressed attention")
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
    max_seq_len=64,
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
    index_source_layers=(
        ((0, 1) if a.two_level_index else (0,)) if a.compression else ()
    ),
    candidate_source_layer=0 if a.two_level_index else -1,
    candidate_topk_blocks=1 if a.two_level_index else 0,
    candidate_block_size=2 if a.two_level_index else 0,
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

    class GroupedOracle(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.register_buffer("weight", weight.reshape(2, 32, 64))

        def forward(self, x):
            x = x.clone()
            ds41_official_kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)
            return torch.einsum("bsgd,grd->bsgr", x, self.weight)

    class FullHead(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x, full_logits=True)

    candidate = copy.deepcopy(model)
    # Parameter deepcopy does not retain the source Linear's ad-hoc scale alias.
    for child in candidate.modules():
        if isinstance(child, module.Linear) and hasattr(child, "scale"):
            child.weight.scale = child.scale
    candidate.head = FullHead(candidate.head)
    for layer in candidate.layers:
        layer.attn.wo_a = GroupedOracle(layer.attn.wo_a.weight)
        layer.attn = NativeAttention(layer.attn, module)
    original = {name: value.clone() for name, value in model.named_buffers()}
    candidate_original = {
        name: value.clone() for name, value in candidate.named_buffers()
    }
    rows = []
    for prefix in (3, 7, 8, 11, 19, 35):
        for name, value in model.named_buffers():
            value.copy_(original[name])
        for name, value in candidate.named_buffers():
            value.copy_(candidate_original[name])
        tokens = torch.randint(0, 128, (1, prefix + 5), device="cuda")
        module.shared_attn = module.SharedAttentionRuntime()
        model(tokens[:, :prefix])
        expected = []
        for position in range(prefix, prefix + 5):
            _, logits, _ = model(tokens[:, position : position + 1], position)
            expected.append(logits)
        expected = torch.stack(expected, dim=1)
        module.shared_attn = module.SharedAttentionRuntime()
        candidate(tokens[:, :prefix])
        with attention_chunk(module, 5):
            _, actual, _ = candidate(tokens[:, prefix:], prefix)
        nmse = float(
            (actual - expected).square().sum()
            / expected.square().sum().clamp_min(1e-30)
        )
        assert torch.equal(actual, expected), (prefix, nmse)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        # Mutable cache payloads must also match after the chunk, not just logits.
        cache_errors = {}
        for layer_id, layer in enumerate(model.layers):
            other = candidate.layers[layer_id].attn.base
            for name, value in layer.attn.named_buffers():
                if name == "freqs_cis" or name.endswith(".freqs_cis"):
                    continue
                actual_buffer = other.get_buffer(name)
                assert torch.equal(
                    value.view(torch.uint8), actual_buffer.view(torch.uint8)
                ), (prefix, layer_id, name)
        rows.append(
            dict(
                prefix=prefix,
                logit_nmse=nmse,
                max_abs_logit_error=float((actual - expected).abs().max()),
                cache_nonexact=cache_errors,
            )
        )
    print(
        json.dumps(
            dict(
                status="PASS",
                compression_ratio=a.compression,
                two_level_index=a.two_level_index,
                rows=rows,
                scope="Small original Transformer sequential vs chunked attention; grouped BF16 projection oracle, not released-model performance",
            ),
            indent=2,
        )
    )
