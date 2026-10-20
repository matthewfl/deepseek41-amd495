"""Random resident official Transformer bound to real request/transaction methods.

No checkpoint tensors, streamed expert cache, precision transitions or disk IO.
This fixture tests control/state integration, never model quality or throughput.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import torch
import ds41_official_kernels as kernels
from ds41_checkpoint import NativeLinear
from ds41_contexts import ContextBank
from ds41_dense import (
    Bf16Dense,
    Bf16Head,
    GroupedOutputProjection,
    NativeGate,
    NativeRMSNorm,
)
from ds41_draft_attention import NativeDraftAttention
from ds41_expert_versions import PrecisionManifest
from ds41_indexer import QueryTiledIndexer
from ds41_indexer_score import FusedIndexerScore
from ds41_index_topk import StableIndexTopK
from ds41_model import NativeAttention, TargetRuntime, native_hc_mixes
from ds41_native import NativeOps


def make_runtime(checkpoint, *, wide_attention=False, compressor_ratio=1):
    checkpoint = Path(checkpoint)
    sys.path.insert(0, str(checkpoint / "inference"))
    sys.modules["kernel"] = kernels
    spec = importlib.util.spec_from_file_location(
        "ds41_small_mtp_runtime", checkpoint / "inference/model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    args = m.ModelArgs(
        max_batch_size=1,
        max_seq_len=96,
        temperature=0,
        dtype="fp8",
        expert_dtype="fp4",
        vocab_size=128,
        dim=128,
        moe_inter_dim=64,
        n_layers=3,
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
        compress_ratios=(1, 1, 1, 0),
        kv_source_layers=(0,),
        index_source_layers=(0, 1),
        candidate_source_layer=0,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        index_n_heads=4,
        index_head_dim=128,
        index_topk=8,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        norm_eps=1e-6,
        swiglu_limit=10,
        dspark_block_size=5,
        dspark_noise_token_id=0,
        dspark_target_layer_ids=(1, 2),
        dspark_markov_rank=32,
        dspark_n_routed_experts=4,
        dspark_n_activated_experts=2,
    )
    if compressor_ratio != 1:
        if compressor_ratio != 2:
            raise ValueError("fixture compressor ratio must be1or2")
        args.compress_ratios = (2, 2, 2, 0)
    if wide_attention:
        args.max_seq_len = 768
        args.n_heads = 64
        args.head_dim = 512
        args.rope_head_dim = 64
        args.o_groups = 8
        args.window_size = 128
        args.index_topk = 512
    with m.set_dtype(torch.bfloat16):
        model = m.Transformer(args)
    ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
    with torch.inference_mode():
        for name, parameter in model.named_parameters():
            if parameter.dtype == torch.float4_e2m1fn_x2:
                parameter.view(torch.uint8).copy_(
                    torch.randint(0, 256, parameter.shape, dtype=torch.uint8)
                )
            elif parameter.dtype == torch.float8_e8m0fnu:
                parameter.view(torch.uint8).fill_(122)
            elif parameter.dtype == torch.float8_e4m3fn:
                parameter.copy_(
                    (torch.randn(parameter.shape, dtype=torch.float32) * 0.2).to(
                        parameter.dtype
                    )
                )
            elif "norm.weight" in name:
                parameter.fill_(1)
            else:
                parameter.copy_(
                    torch.randn(parameter.shape, dtype=torch.float32) * 0.02
                )
        for name, child in list(model.named_modules()):
            replacement = None
            if isinstance(child, m.Linear):
                if child.weight.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
                    replacement = NativeLinear(
                        child.weight,
                        child.scale,
                        8 if child.weight.dtype == torch.float8_e4m3fn else 4,
                        ops,
                        "synthetic:" + name,
                    )
                elif child.weight.dtype == torch.bfloat16:
                    replacement = Bf16Dense(
                        child.weight, output_dtype=torch.bfloat16, ops=ops
                    )
                elif (
                    child.weight.dtype == torch.float32
                    and ".compressor." in name
                    and compressor_ratio == 2
                ):
                    # Synthetic checkpoint-style BF16 storage, with F32 pooling outputs.
                    replacement = Bf16Dense(
                        child.weight.to(torch.bfloat16),
                        output_dtype=torch.float32,
                        ops=ops,
                    )
            elif isinstance(child, m.RMSNorm):
                replacement = NativeRMSNorm(child, ops=ops)
            if replacement is not None:
                parent, _, leaf = name.rpartition(".")
                setattr(model.get_submodule(parent), leaf, replacement)
        model.head = Bf16Head(model.head.weight.to(torch.bfloat16), ops=ops)
        selector, scores = StableIndexTopK(), FusedIndexerScore()
        m.Block.hc_mixes = native_hc_mixes
        for layer in list(model.layers) + list(model.mtp):
            layer._native_control_ops = ops
            layer.ffn.gate = NativeGate(layer.ffn.gate, ops=ops)
            base = layer.attn
            n, k = base.wo_a.weight.shape
            weight = (torch.randn(n, k, dtype=torch.float32) * 0.2).to(
                torch.float8_e4m3fn
            )
            scales = torch.full((n // 32, k // 32), 120, dtype=torch.uint8)
            base.wo_a = GroupedOutputProjection(
                NativeLinear(weight, scales, 8, ops, "synthetic:wo_a"),
                base.n_local_groups,
            )
            if layer.layer_id < args.n_layers:
                if base.indexer is not None:
                    base.indexer.forward = QueryTiledIndexer(
                        base.indexer,
                        m,
                        workspace_bytes=16 << 20,
                        max_rows=16,
                        selector=selector,
                        score_backend=scores,
                    )
                layer.attn = NativeAttention(base, m, batch_chunk_index=True)
            else:
                layer.attn = NativeDraftAttention(base, m)
                layer.head = model.head
        model.eval()

    r = TargetRuntime.__new__(TargetRuntime)
    r._call_lock = threading.RLock()
    r._closed = False
    r.device = torch.cuda.current_device()
    r._stream = torch.cuda.current_stream().cuda_stream
    r.args, r.model, r.helpers = args, model, m
    r.position, r._failed, r.last_precision_epoch = 0, False, None
    r.mtp_enabled, r.deterministic_math, r.compiled_math_enabled = True, True, False
    r._transactions = {}
    r.precision_manifest = PrecisionManifest()
    r.precision_transitions = r.route_journal = r.sample_transactions = None
    r.retention_policy = r.native_promotions = r.local_initial_tiers = None
    r.pool = SimpleNamespace(transient_fp4=None, ops=ops)
    r._expert_view = SimpleNamespace()
    r.dense_vendor, r.dense_vendor_prefill_only = None, True
    slots = []
    for child in model.modules():
        for name, value in child.named_buffers(recurse=False):
            if name in (
                "window_kv_cache",
                "compress_kv_cache",
                "k_cache",
                "kv_state",
                "score_state",
            ):
                slots.append((child, name, value.clone()))
    size = sum(v.numel() * v.element_size() for _, _, v in slots)
    r._contexts = ContextBank(slots, budget=12 * size)
    return r
