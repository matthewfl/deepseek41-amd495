"""Production attention block with random native weights and resident 64K KV.

One ratio1 KV/index source at released dimensions; no candidate-block filter.
Includes projection, normalization, RoPE, compressor/index and ring updates.
Excludes HC, experts, other layers, checkpoint IO and model quality/TPS claims.
"""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
import torch
import ds41_official_kernels as kernels
from ds41_attention import FusedSparseAttention
from ds41_attention_banks import GatheredKVAttention
from ds41_checkpoint import NativeLinear
from ds41_chunk_index import BatchedChunkIndexer
from ds41_dense import Bf16Dense, GroupedOutputProjection, NativeRMSNorm
from ds41_grouped_decode import GroupedDecode
from ds41_index_topk import StableIndexTopK
from ds41_indexer import QueryTiledIndexer
from ds41_indexer_score import FusedIndexerScore
from ds41_model import NativeAttention, attention_chunk
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--checkpoint",
    type=Path,
    default=Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017"),
)
p.add_argument(
    "--report", type=Path, default=Path("records/synthetic-attention-block.json")
)
p.add_argument("--profile", action="store_true")
a = p.parse_args()
report = dict(status="running", scope=__doc__, context=65536, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


save()
backend = None
try:
    torch.set_num_threads(32)
    torch.manual_seed(4951017)
    sys.path.insert(0, str(a.checkpoint / "inference"))
    sys.modules["kernel"] = kernels
    spec = importlib.util.spec_from_file_location(
        "ds41_synthetic_attention", a.checkpoint / "inference/model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    config = json.loads((a.checkpoint / "inference/config.json").read_text())
    config.update(
        max_batch_size=1,
        max_seq_len=65536 + 16,
        n_layers=1,
        n_mtp_layers=0,
        compress_ratios=[1],
        kv_source_layers=[0],
        index_source_layers=[0],
        candidate_source_layer=-1,
    )
    args = m.ModelArgs(**config)
    with torch.inference_mode(), torch.device("cuda"):
        began = time.monotonic()
        # Explicit defaults size buffers like the production native skeleton;
        # Linear's separate module-global default remains native FP8.
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            base = m.Attention(0, args)
        finally:
            torch.set_default_dtype(previous_dtype)
        for name, param in base.named_parameters():
            if param.dtype == torch.float8_e8m0fnu:
                param.view(torch.uint8).fill_(120)
            elif param.dtype == torch.float8_e4m3fn:
                param.copy_(
                    (torch.randn(param.shape, dtype=torch.float32) * 0.2).to(
                        param.dtype
                    )
                )
            elif "norm.weight" in name:
                param.fill_(1)
            else:
                param.copy_(torch.randn(param.shape, dtype=torch.float32) * 0.02)
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        # Replace modules in a frozen traversal, as in target assembly. wo_a is
        # reconstructed as random original-format FP8, not the Python BF16 copy.
        for name, child in list(base.named_modules()):
            if not name or name == "wo_a":
                continue
            replacement = None
            if isinstance(child, m.Linear):
                if child.weight.dtype == torch.float8_e4m3fn:
                    replacement = NativeLinear(
                        child.weight, child.scale, 8, ops, "synthetic:" + name
                    )
                else:
                    replacement = Bf16Dense(
                        child.weight, output_dtype=torch.bfloat16, ops=ops
                    )
            elif isinstance(child, m.RMSNorm):
                replacement = NativeRMSNorm(child, ops=ops)
            if replacement is not None:
                parent_name, _, leaf = name.rpartition(".")
                parent = base.get_submodule(parent_name) if parent_name else base
                setattr(parent, leaf, replacement)
        w = (torch.randn(8192, 4096, dtype=torch.float32) * 0.2).to(torch.float8_e4m3fn)
        scales = torch.full((256, 128), 120, dtype=torch.uint8)
        base.wo_a = GroupedOutputProjection(
            NativeLinear(w, scales, 8, ops, "synthetic:wo_a"), 8
        )
        base.window_kv_cache.normal_(0, 0.1)
        base.compress_kv_cache.normal_(0, 0.1)
        base.indexer.k_cache.normal_(0, 0.1)
        base.indexer.forward = QueryTiledIndexer(
            base.indexer,
            m,
            workspace_bytes=128 << 20,
            selector=StableIndexTopK(),
            score_backend=FusedIndexerScore(),
        )
        fused_attention = FusedSparseAttention()
        block = NativeAttention(base, m, attention=fused_attention)
        backend = GroupedDecode(256 << 20, ops=ops)
        gathered_attention = GatheredKVAttention(attention=fused_attention)
        chunk_index = BatchedChunkIndexer()
        # Restore only mutable ring/tail rows, never replay/prefill the prefix.
        initial_window = base.window_kv_cache.clone()
        initial_compressed_tail = base.compress_kv_cache[:, 65536:].clone()
        initial_index_tail = base.indexer.k_cache[:, 65536:].clone()

        def reset():
            base.window_kv_cache.copy_(initial_window)
            base.compress_kv_cache[:, 65536:].copy_(initial_compressed_tail)
            base.indexer.k_cache[:, 65536:].copy_(initial_index_tail)
            m.shared_attn = m.SharedAttentionRuntime()

        def bind(mode):
            base.wo_a.decode_executor = backend if mode != "native" else None
            block.attention_banks = (
                gathered_attention if mode in ("selected_kv", "chunk_index") else None
            )
            block.chunk_index = chunk_index if mode == "chunk_index" else None
            for name in ("wq_a", "wq_b", "wo_b"):
                getattr(base, name).decode_executor = (
                    backend
                    if mode in ("grouped_dense", "selected_kv", "chunk_index")
                    else None
                )

        torch.cuda.synchronize()
        report["preparation_seconds"] = time.monotonic() - began
        report["allocated_bytes"] = torch.cuda.memory_allocated()
        report["geometry"] = {
            name: getattr(args, name)
            for name in (
                "dim",
                "n_heads",
                "head_dim",
                "q_lora_rank",
                "o_groups",
                "o_lora_rank",
                "window_size",
                "index_n_heads",
                "index_head_dim",
                "index_topk",
            )
        }
        for rows in (1, 5):
            x = torch.randn(1, rows, 5120, dtype=torch.bfloat16) * 0.1

            def call():
                with attention_chunk(m, rows):
                    return block(x, 65536)

            reset()
            bind("native")
            expected = call()
            expected_state = (
                base.window_kv_cache.clone(),
                base.compress_kv_cache[:, 65536:].clone(),
                base.indexer.k_cache[:, 65536:].clone(),
            )
            case = dict(rows=rows, modes={})
            for mode in (
                "native",
                "grouped",
                "grouped_dense",
                "selected_kv",
                "chunk_index",
            ):
                reset()
                bind(mode)
                began = time.monotonic()
                actual = call()
                torch.cuda.synchronize()
                first = time.monotonic() - began
                error = float(
                    (actual.float() - expected.float()).square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                )
                assert torch.isfinite(actual).all() and error < 1e-5, (
                    mode,
                    rows,
                    error,
                )
                if mode == "grouped_dense":
                    before_gather = actual.clone()
                if mode == "selected_kv":
                    assert torch.equal(actual, before_gather), (
                        rows,
                        "gather changed attention output",
                    )
                    before_chunk = actual.clone()
                if mode == "chunk_index":
                    assert torch.equal(actual, before_chunk), (
                        rows,
                        "chunk index changed output",
                    )
                state = (
                    base.window_kv_cache,
                    base.compress_kv_cache[:, 65536:],
                    base.indexer.k_cache[:, 65536:],
                )
                assert all(
                    torch.equal(left, right)
                    for left, right in zip(state, expected_state)
                ), (mode, rows, "cache mismatch")
                wall, gpu = [], []
                for _ in range(3):
                    reset()
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    began = time.monotonic()
                    start.record()
                    actual = call()
                    end.record()
                    end.synchronize()
                    wall.append((time.monotonic() - began) * 1000)
                    gpu.append(start.elapsed_time(end))
                case["modes"][mode] = dict(
                    first_seconds=first,
                    nmse=error,
                    cache_exact=True,
                    wall_ms=statistics.median(wall),
                    gpu_ms=statistics.median(gpu),
                )
                if mode == "selected_kv":
                    case["modes"][mode]["exact_to_grouped_dense"] = True
                if mode == "chunk_index":
                    case["modes"][mode]["exact_to_selected_kv"] = True
            if a.profile:
                reset()
                bind("chunk_index")
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as profile:
                    call()
                    torch.cuda.synchronize()
                trace = a.report.with_name(a.report.stem + f"-{rows}-trace.json")
                profile.export_chrome_trace(str(trace))
                with gzip.open(str(trace) + ".gz", "wb") as out:
                    out.write(trace.read_bytes())
                trace.unlink()
                case["trace"] = str(trace) + ".gz"
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
        report["backend"] = backend.stats()
        report["selected_kv"] = gathered_attention.stats()
        report["chunk_index"] = chunk_index.stats()
        assert chunk_index.calls > 0 and base.indexer.forward.continued_calls > 0
        bind("native")
        backend.close()
        backend = None
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
finally:
    if backend is not None:
        backend.close()
