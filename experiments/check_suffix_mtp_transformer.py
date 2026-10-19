"""Small official Transformer: full/suffix MTP features, cache state and later draft.

Random native FP8/FP4 weights, no released model loading and no TPS claim.
"""

import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import ds41_official_kernels as kernels
from ds41_draft_attention import NativeDraftAttention
from ds41_dense import NativeGate, Bf16Dense, NativeRMSNorm
from ds41_indexer import QueryTiledIndexer
from ds41_model import NativeAttention, native_hc_mixes
from ds41_suffix_prefill import SuffixPrefill

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument(
    "--report", type=Path, default=Path("records/suffix-mtp-transformer.json")
)
p.add_argument("--stable-index-ties", action="store_true")
p.add_argument("--fused-index-scores", action="store_true")
p.add_argument(
    "--selector-implementation", choices=("argsort", "priority"), default="argsort"
)
a = p.parse_args()
sys.path.insert(0, str(a.checkpoint / "inference"))
sys.modules["kernel"] = kernels
spec = importlib.util.spec_from_file_location(
    "ds41_suffix_mtp_small", a.checkpoint / "inference/model.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
torch.set_num_threads(32)
torch.set_default_device("cuda")
torch.manual_seed(4951017)
args = m.ModelArgs(
    max_batch_size=1,
    max_seq_len=272,
    temperature=0,
    dtype="fp8",
    expert_dtype="fp4",
    vocab_size=128,
    dim=128,
    moe_inter_dim=64,
    n_layers=8,
    n_mtp_layers=1,
    n_heads=4,
    n_routed_experts=4,
    n_activated_experts=2,
    q_lora_rank=64,
    head_dim=32,
    rope_head_dim=32,
    o_groups=2,
    o_lora_rank=32,
    window_size=8,
    compress_ratios=(0, 0, 2, 1, 1, 1, 1, 1, 0),
    kv_source_layers=(2, 3),
    index_source_layers=(2, 3, 4, 6),
    index_n_heads=4,
    index_head_dim=128 if a.fused_index_scores else 32,
    index_topk=8,
    hc_mult=2,
    hc_sinkhorn_iters=4,
    norm_eps=1e-6,
    swiglu_limit=10,
    dspark_block_size=5,
    dspark_noise_token_id=0,
    dspark_target_layer_ids=(5, 6, 7),
    dspark_markov_rank=32,
    dspark_n_routed_experts=4,
    dspark_n_activated_experts=2,
)
with m.set_dtype(torch.bfloat16):
    model = m.Transformer(args)
with torch.inference_mode():
    for name, param in model.named_parameters():
        if param.dtype == torch.float4_e2m1fn_x2:
            param.view(torch.uint8).copy_(
                torch.randint(0, 256, param.shape, dtype=torch.uint8)
            )
        elif param.dtype == torch.float8_e8m0fnu:
            param.view(torch.uint8).fill_(122)
        elif param.dtype == torch.float8_e4m3fn:
            param.copy_(
                (torch.randn(param.shape, dtype=torch.float32) * 0.2).to(param.dtype)
            )
        elif "norm.weight" in name:
            param.fill_(1)
        else:
            param.copy_(torch.randn(param.shape, dtype=torch.float32) * 0.05)

    class Grouped(torch.nn.Module):
        def __init__(self, base, groups, rank):
            super().__init__()
            self.register_buffer("weight", base.weight.reshape(groups, rank, -1))

        def forward(self, x):
            x = x.clone()
            kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)
            return torch.stack(
                [
                    kernels.ops().bf16_linear(
                        x[..., group, :].contiguous(),
                        weight,
                        output_dtype=torch.bfloat16,
                    )
                    for group, weight in enumerate(self.weight)
                ],
                dim=-2,
            )

    def stable_topk(value, k, dim=-1, largest=True, sorted=True, *, out=None):
        if out is not None:
            raise NotImplementedError("diagnostic stable topk has no out argument")
        indices = value.argsort(dim=dim, descending=largest, stable=True).narrow(
            dim, 0, k
        )
        return torch.return_types.topk((value.gather(dim, indices), indices))

    class StableQueryIndexer(QueryTiledIndexer):
        # Test-only replacement inside an indexer call, including its source
        # fallback. It isolates tie selection; it is not a fast serving kernel.
        def __call__(self, *args, **kwargs):
            with patch.object(torch.Tensor, "topk", stable_topk):
                return super().__call__(*args, **kwargs)

        def suffix(self, *args, **kwargs):
            with patch.object(torch.Tensor, "topk", stable_topk):
                return super().suffix(*args, **kwargs)

    from ds41_index_topk import StableIndexTopK

    priority_selector = (
        StableIndexTopK()
        if a.stable_index_ties and a.selector_implementation == "priority"
        else None
    )

    from ds41_indexer_score import FusedIndexerScore

    score_backend = FusedIndexerScore() if a.fused_index_scores else None

    # Keep row arithmetic fixed while testing dependency scheduling. Vendor
    # batch-shape changes are an independent numerical experiment.
    for name, child in list(model.named_modules()):
        if isinstance(child, m.RMSNorm):
            replacement = NativeRMSNorm(child, ops=kernels.ops())
        elif isinstance(child, m.Linear) and child.weight.dtype == torch.bfloat16:
            replacement = Bf16Dense(
                child.weight, output_dtype=torch.bfloat16, ops=kernels.ops()
            )
        else:
            continue
        parent, attribute = name.rsplit(".", 1) if "." in name else ("", name)
        setattr(model.get_submodule(parent), attribute, replacement)
    m.Block.hc_mixes = native_hc_mixes
    for layer in list(model.layers) + list(model.mtp):
        layer._native_control_ops = kernels.ops()
        layer.ffn.gate = NativeGate(layer.ffn.gate, ops=kernels.ops())
        base = layer.attn
        base.wo_a = Grouped(base.wo_a, base.n_local_groups, base.o_lora_rank)
        if layer.layer_id < args.n_layers:
            if base.indexer is not None:
                scorer_type = (
                    StableQueryIndexer
                    if a.stable_index_ties and priority_selector is None
                    else QueryTiledIndexer
                )
                base.indexer.forward = scorer_type(
                    base.indexer,
                    m,
                    workspace_bytes=16 << 20,
                    max_rows=16,
                    score_backend=score_backend,
                    **(
                        {"selector": priority_selector}
                        if priority_selector is not None
                        else {}
                    )
                )
            layer.attn = NativeAttention(base, m)
        else:
            layer.attn = NativeDraftAttention(base, m)

    class View:
        def routed_positions(self, first, phase):
            return nullcontext()

    view = View()
    suffix = SuffixPrefill(model, m, args, view)
    initial = {name: b.clone() for name, b in model.named_buffers()}

    def reset():
        for name, b in model.named_buffers():
            b.copy_(initial[name])
        m.shared_attn = m.SharedAttentionRuntime()

    def error(expected, actual, *, allow_infinite=False):
        assert expected.shape == actual.shape
        finite = torch.isfinite(expected)
        if allow_infinite:
            assert torch.equal(finite, torch.isfinite(actual))
            assert torch.equal(expected[~finite], actual[~finite])
        else:
            assert finite.all() and torch.isfinite(actual).all()
        dtype = torch.complex64 if expected.is_complex() else torch.float32
        expected, actual = expected[finite], actual[finite]
        e = expected.to(dtype) - actual.to(dtype)
        return dict(
            nmse=float(
                e.abs().square().sum()
                / expected.to(dtype).abs().square().sum().clamp_min(1e-30)
            ),
            max_abs_error=float(e.abs().max()) if e.numel() else 0.0,
            exact=bool(torch.equal(expected, actual)),
        )

    ids = torch.randint(0, args.vocab_size, (1, 257))
    results = []
    reference = []
    reference_buffers = None
    for mode in ("full", "suffix", "full_repeat"):
        reset()
        call = suffix if mode == "suffix" else model.forward
        token, logits, features = call(ids, 0)
        if mode == "full":
            reference.append(
                (
                    logits.clone(),
                    features[:, -args.window_size :].clone(),
                    token.clone(),
                )
            )
            reference_buffers = {n: b.clone() for n, b in model.named_buffers()}
        row = dict(
            mode=mode,
            feature_shape=list(features.shape),
            initial_features=error(reference[0][1], features[:, -args.window_size :]),
            initial_logits=error(reference[0][0], logits),
            cache_max_nmse=0.0,
        )
        for name, b in model.named_buffers():
            row["cache_max_nmse"] = max(
                row["cache_max_nmse"],
                error(reference_buffers[name], b, allow_infinite=True)["nmse"],
            )
        # Project/seed only the real final window, using its logical positions.
        tail = features[:, -args.window_size :]
        main_x = model.mtp[0].main_norm(model.mtp[0].main_proj(tail))
        for layer in model.mtp:
            layer.attn.seed(main_x, 257 - args.window_size)
        if mode == "full":
            draft_state = [
                layer.attn.base.window_kv_cache.clone() for layer in model.mtp
            ]
        row["draft_seed"] = [
            error(expected, layer.attn.base.window_kv_cache)
            for expected, layer in zip(draft_state, model.mtp)
        ]
        draft, draft_logits, confidence = model.forward_spec(
            reference[0][2].reshape(1), tail[:, -1:], 256
        )
        if mode == "full":
            draft_reference = (draft.clone(), draft_logits.clone())
        row["draft_logits"] = error(draft_reference[1], draft_logits)
        row["draft_ids_equal"] = bool(torch.equal(draft_reference[0], draft))
        # Teacher-forced target continuation must keep complete feature rows.
        continuation = []
        for step in range(3):
            known = reference[step][2] if step else reference[0][2]
            token, logits, features = model(known.reshape(1, 1), 257 + step)
            if mode == "full":
                reference.append((logits.clone(), features.clone(), token.clone()))
            continuation.append(
                dict(
                    logits=error(reference[step + 1][0], logits),
                    features=error(reference[step + 1][1], features),
                )
            )
        row["continuation"] = continuation
        results.append(row)
        print(json.dumps(row), flush=True)
        a.report.write_text(
            json.dumps(
                dict(
                    status="running",
                    scope=__doc__,
                    stable_index_ties=a.stable_index_ties,
                    selector_implementation=a.selector_implementation,
                    fused_index_scores=a.fused_index_scores,
                    cases=results,
                    suffix=suffix.stats(),
                ),
                indent=2,
            )
            + "\n"
        )
    try:
        for row in results:
            assert (
                row["initial_features"]["nmse"] < 1e-5
                and row["initial_logits"]["nmse"] < 1e-5
            )
            assert row["cache_max_nmse"] < 1e-5
            assert all(x["nmse"] < 1e-5 for x in row["draft_seed"])
            assert row["draft_logits"]["nmse"] < 1e-5 and row["draft_ids_equal"]
            assert all(
                x["logits"]["nmse"] < 1e-5 and x["features"]["nmse"] < 1e-5
                for x in row["continuation"]
            )
            if row["mode"] == "full_repeat":
                assert row["initial_features"]["exact"]
                assert row["initial_logits"]["exact"]
    except AssertionError:
        failed = json.loads(a.report.read_text())
        failed["status"] = "failed"
        failed["failure"] = "numerical comparison assertion"
        a.report.write_text(json.dumps(failed, indent=2) + "\n")
        raise
    a.report.write_text(
        json.dumps(
            dict(
                status="pass",
                scope=__doc__,
                stable_index_ties=a.stable_index_ties,
                selector_implementation=a.selector_implementation,
                fused_index_scores=a.fused_index_scores,
                cases=results,
                suffix=suffix.stats(),
            ),
            indent=2,
        )
        + "\n"
    )
