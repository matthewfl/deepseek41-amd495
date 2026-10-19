"""Actual-sized random index source/consumer chunks at64K, including candidates.

No checkpoint weights or initial prefix execution. Compare sequential causal
indexing with batching, including appended keys, KV and per-position masks/IDs.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import ds41_official_kernels as kernels
from ds41_checkpoint import NativeLinear
from ds41_chunk_index import BatchedChunkIndexer
from ds41_dense import Bf16Dense, NativeRMSNorm
from ds41_indexer import QueryTiledIndexer
from ds41_indexer_score import FusedIndexerScore
from ds41_index_topk import StableIndexTopK
from ds41_native import NativeOps

torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017")
path = Path("records/chunk-index-candidates.json")
report = dict(status="running", scope=__doc__, context=65536, rows=5, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    sys.path.insert(0, str(checkpoint / "inference"))
    sys.modules["kernel"] = kernels
    spec = importlib.util.spec_from_file_location(
        "ds41_chunk_index_candidates", checkpoint / "inference/model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    config = json.loads((checkpoint / "inference/config.json").read_text())
    config.update(
        n_layers=2,
        n_mtp_layers=0,
        max_batch_size=1,
        max_seq_len=65536 + 5,
        compress_ratios=[1, 1],
        kv_source_layers=[0],
        index_source_layers=[0, 1],
        candidate_source_layer=0,
    )
    args = m.ModelArgs(**config)
    with torch.inference_mode(), torch.device("cuda"):
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        selector, scores = StableIndexTopK(), FusedIndexerScore()

        def initialize(root):
            for name, parameter in root.named_parameters():
                if parameter.dtype == torch.float8_e8m0fnu:
                    parameter.view(torch.uint8).fill_(120)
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
            for name, child in list(root.named_modules()):
                if not name:
                    continue
                value = None
                if isinstance(child, m.Linear):
                    value = (
                        NativeLinear(
                            child.weight, child.scale, 8, ops, "synthetic:" + name
                        )
                        if child.weight.dtype == torch.float8_e4m3fn
                        else Bf16Dense(
                            child.weight, output_dtype=torch.bfloat16, ops=ops
                        )
                    )
                elif isinstance(child, m.RMSNorm):
                    value = NativeRMSNorm(child, ops=ops)
                if value is not None:
                    parent_name, _, leaf = name.rpartition(".")
                    setattr(
                        root.get_submodule(parent_name) if parent_name else root,
                        leaf,
                        value,
                    )

        frequencies = m.precompute_freqs_cis(
            64,
            65541,
            65536,
            args.compress_rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
        )
        first, rows = 65536, 5
        x = torch.randn(1, rows, 5120, dtype=torch.bfloat16) * 0.1
        qr = torch.randn(1, rows, 1280, dtype=torch.bfloat16) * 0.1
        previous = m.SharedAttentionRuntime()
        m.shared_attn = previous
        source_states = None
        for layer in (0, 1):
            with m.set_dtype(torch.bfloat16):
                indexer = m.Indexer(args, layer)
                compressor = m.Compressor(args, layer) if layer == 0 else None
            initialize(indexer)
            if compressor is not None:
                initialize(compressor)
            indexer.freqs_cis = frequencies
            indexer.forward = QueryTiledIndexer(
                indexer,
                m,
                workspace_bytes=128 << 20,
                selector=selector,
                score_backend=scores,
            )
            compressed = (
                torch.randn(1, first + rows, 512, dtype=torch.bfloat16) * 0.1
                if layer == 0
                else source_states[0].compress_kv
            )
            if layer == 0:
                indexer.k_cache.normal_(0, 0.1)
                initial_key_tail = indexer.k_cache[:, first:].clone()
                initial_compressed_tail = compressed[:, first:].clone()
            base = SimpleNamespace(
                indexer=indexer,
                compressor=compressor,
                compress_ratio=1,
                is_index_source=True,
                is_kv_source=layer == 0,
                freqs_cis=frequencies,
                rope_head_dim=64,
                window_size=128,
                compress_kv_cache=compressed,
            )

            def states():
                result = [m.SharedAttentionRuntime() for _ in range(rows)]
                if source_states is not None:
                    for out, source in zip(result, source_states):
                        out.compress_kv, out.index_k = (
                            source.compress_kv,
                            source.index_k,
                        )
                        out.candidates = source.candidates
                return result

            sequential = states()
            for i, state in enumerate(sequential):
                m.shared_attn = state
                latent = (
                    compressor(x[:, i : i + 1], first + i)
                    if compressor is not None
                    else None
                )
                state.topk_idxs = indexer(
                    x[:, i : i + 1], qr[:, i : i + 1], latent, first + i, 128
                )
                if latent is not None:
                    m.apply_rotary_emb(
                        latent[..., -64:], frequencies[first + i : first + i + 1]
                    )
                    kernels.fp4_act_quant(
                        latent, 16, True, scale_dtype=torch.float8_e4m3fn
                    )
                    compressed[:, first + i : first + i + 1] = latent
                    state.compress_kv = compressed
            m.shared_attn = previous
            if layer == 0:
                expected_key_tail = indexer.k_cache[:, first:].clone()
                expected_compressed_tail = compressed[:, first:].clone()
                indexer.k_cache[:, first:].copy_(initial_key_tail)
                compressed[:, first:].copy_(initial_compressed_tail)
            batched = states()
            batcher = BatchedChunkIndexer()
            assert batcher.prepare(base, m, batched, x, qr, first)
            assert m.shared_attn is previous
            for i, (left, right) in enumerate(zip(sequential, batched)):
                assert torch.equal(left.topk_idxs, right.topk_idxs), (
                    layer,
                    i,
                    "selected IDs",
                )
                assert torch.equal(left.candidates, right.candidates), (
                    layer,
                    i,
                    "candidate mask",
                )
                assert right.candidates.shape[-1] == first + i + 1
                assert (
                    right.topk_idxs.min() >= 128
                    and right.topk_idxs.max() < 128 + first + i + 1
                )
            if layer == 0:
                assert torch.equal(indexer.k_cache[:, first:], expected_key_tail)
                assert torch.equal(compressed[:, first:], expected_compressed_tail)
                source_states = batched
            report["cases"].append(
                dict(
                    layer=layer,
                    role="candidate_source" if layer == 0 else "candidate_consumer",
                    selected_ids_exact=True,
                    masks_exact=True,
                    causal_ids=True,
                    shared_state_restored=True,
                    appended_cache_exact=True if layer == 0 else None,
                    batcher=batcher.stats(),
                )
            )
            save()
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
