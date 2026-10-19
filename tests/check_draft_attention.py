"""Small DSpark flow comparison; grouped native projection is tested separately."""

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import torch
import ds41_official_kernels as kernels
from ds41_draft_attention import NativeDraftAttention

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.checkpoint / "inference"))
sys.modules["kernel"] = kernels
spec = importlib.util.spec_from_file_location(
    "ds41_draft_reference", a.checkpoint / "inference/model.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
m.default_dtype = torch.bfloat16
torch.set_default_device("cuda")
torch.manual_seed(495)
args = m.ModelArgs(
    max_batch_size=1,
    max_seq_len=64,
    dim=128,
    n_layers=1,
    n_heads=4,
    q_lora_rank=64,
    head_dim=32,
    rope_head_dim=32,
    o_groups=2,
    o_lora_rank=32,
    window_size=8,
    compress_ratios=(0,),
)
with m.set_dtype(torch.bfloat16):
    reference = m.DSparkAttention(0, args)
with torch.inference_mode():
    for name, parameter in reference.named_parameters():
        if "norm.weight" in name:
            parameter.fill_(1)
        else:
            parameter.copy_(torch.randn_like(parameter) * 0.05)
    candidate_base = copy.deepcopy(reference)

    class GroupedReference(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.register_buffer("weight", weight.reshape(2, 32, 64))

        def forward(self, x):
            x = x.clone()
            kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)
            return torch.einsum("bsgd,grd->bsgr", x, self.weight)

    candidate_base.wo_a = GroupedReference(candidate_base.wo_a.weight)
    candidate = NativeDraftAttention(candidate_base, m)
    cases = []
    for prefix in (3, 8, 11, 19):
        reference.window_kv_cache.zero_()
        candidate_base.window_kv_cache.zero_()
        features = torch.randn(1, prefix, 128, dtype=torch.bfloat16) * 0.1
        dummy = torch.zeros(1, 5, 128, dtype=torch.bfloat16)
        reference(dummy, 0, features)
        candidate(dummy, 0, features)
        assert torch.equal(reference.window_kv_cache, candidate_base.window_kv_cache)
        candidate_base.window_kv_cache.zero_()
        tail_rows = min(prefix, args.window_size)
        candidate.seed(features[:, -tail_rows:], prefix - tail_rows)
        assert torch.equal(reference.window_kv_cache, candidate_base.window_kv_cache)
        for position in (prefix - 1, prefix, prefix + 1):
            last = torch.randn(1, 1, 128, dtype=torch.bfloat16) * 0.1
            x = torch.randn(1, 5, 128, dtype=torch.bfloat16) * 0.1
            expected = reference(x.clone(), position, last)
            actual = candidate(x.clone(), position, last)
            assert torch.equal(expected, actual), (
                prefix,
                position,
                (expected - actual).abs().max().item(),
            )
            assert torch.equal(
                reference.window_kv_cache, candidate_base.window_kv_cache
            )
        cases.append(prefix)
    print(
        json.dumps(
            dict(
                status="PASS",
                prefix_lengths=cases,
                draft_calls=12,
                output_and_window_exact=True,
                complete_initial_tail_seed_exact=True,
                scope="Small BF16 projection flow oracle; not released-model quality or native grouped projection qualification",
            ),
            indent=2,
        )
    )
