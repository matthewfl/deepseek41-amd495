"""Released MoE with a GPU cache smaller than one token's expert set."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import torch
import ds41_official_kernels
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import CachedMoE, GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
checkpoint = NativeCheckpoint(a.catalog)
root = Path(checkpoint.metadata["source_root"])
sys.path.insert(0, str(root / "inference"))
sys.modules["kernel"] = ds41_official_kernels
spec = importlib.util.spec_from_file_location(
    "ds41_cached_moe_reference", root / "inference/model.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
args = module.ModelArgs(
    dim=5120,
    moe_inter_dim=2304,
    n_routed_experts=384,
    n_activated_experts=6,
    route_scale=1.5,
    swiglu_limit=10,
    expert_dtype="fp4",
)
with module.set_dtype(torch.bfloat16), torch.device("meta"):
    reference = module.MoE(0, args)
for name in ("weight", "bias", "bias_vl"):
    tensor = checkpoint.tensor("layers.0.ffn.gate." + name, max_bytes=8 << 20)
    setattr(reference.gate, name, torch.nn.Parameter(tensor, requires_grad=False))


def load_expert(expert, prefix):
    for name in ("w1", "w2", "w3"):
        setattr(
            expert, name, checkpoint.linear(prefix + "." + name, max_bytes=16 << 20)
        )


load_expert(reference.shared_experts, "layers.0.ffn.shared_experts")
torch.manual_seed(495)
x = torch.randn((1, 2, 5120), dtype=torch.bfloat16, device="cuda")
with torch.inference_mode():
    _, indices = reference.gate(x.reshape(-1, 5120))
    selected = sorted(set(indices.cpu().flatten().tolist()))
    for expert in selected:
        load_expert(reference.experts[expert], f"layers.0.ffn.experts.{expert}")
    expected = reference(x)
size = 18800640
pool = GpuExpertPool(
    checkpoint, gpu_budget=2 * size, cpu_budget=8 * size, workers=4, prefetch_limit=6
)
cached = CachedMoE(
    reference.gate, reference.shared_experts, pool, family="main", layer=0, dim=5120
)
actual = cached(x)
torch.cuda.synchronize()
assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
stats = pool.stats()
assert stats["loads"] == len(selected) and stats["evictions"] >= len(selected) - 2
assert (
    stats["resident_payload_bytes"] <= 2 * size and stats["reserved_payload_bytes"] == 0
)
assert stats["pinned_versions"] == 0
pool.set_budget(0, reclaim=True)
assert pool.stats()["resident_payload_bytes"] == 0
result = {
    "status": "PASS",
    "source_identity": checkpoint.metadata["source_identity"],
    "layer": 0,
    "router_experts": 384,
    "selected_experts": selected,
    "tokens": 2,
    "selected_per_token": 6,
    "unique_selected": len(selected),
    "gpu_capacity_experts": 2,
    "output_bf16_values_exact": actual.numel(),
    "pool_stats_before_shrink": stats,
    "payload_after_shrink": pool.stats()["resident_payload_bytes"],
    "shared_expert_precision": "official FP8/E8M0",
    "scope": "Released layer-0 routed/shared MoE and original Gate; cache-backed two-token prefill vs original MoE with all selected experts resident; no full-model quality, mixed-tier or TPS claim",
}
pool.close()
checkpoint.close()
print(json.dumps(result, indent=2))
