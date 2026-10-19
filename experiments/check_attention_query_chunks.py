"""Bounded attention Q/output projection using small random submodels; no LLM load."""

import json
from pathlib import Path
from types import SimpleNamespace
import torch
from ds41_model import NativeAttention
from ds41_attention import FusedSparseAttention

torch.set_num_threads(32)
torch.manual_seed(4951017)


def rotary(x, frequencies, inverse=False):
    # Nontrivial independent per-position rotation checks global row slicing.
    a, b = x.float().chunk(2, -1)
    c, s = frequencies[:, 0], frequencies[:, 1]
    while c.ndim < a.ndim:
        c = c.unsqueeze(0) if c.ndim == 1 else c.unsqueeze(-1)
    while s.ndim < a.ndim:
        s = s.unsqueeze(0) if s.ndim == 1 else s.unsqueeze(-1)
    if inverse:
        s = -s
    x.copy_(torch.cat([a * c - b * s, a * s + b * c], -1))


class Base(torch.nn.Module):
    def __init__(self, sequence, compressed):
        super().__init__()
        self.n_local_heads = 32
        self.head_dim = 512
        self.rope_head_dim = 64
        self.n_local_groups = 1
        self.compress_ratio = 4 if compressed else 0
        self.softmax_scale = 512**-0.5
        self.attn_sink = torch.randn(32, device="cuda", dtype=torch.float32)
        angles = torch.arange(sequence, device="cuda", dtype=torch.float32) * 0.017
        self.freqs_cis = torch.stack([angles.cos(), angles.sin()], -1)

        def linear(n, k):
            return torch.nn.Linear(
                k, n, bias=False, device="cuda", dtype=torch.bfloat16
            )

        self.wq_a = linear(128, 128)
        self.q_norm = torch.nn.Identity()
        self.wq_b = linear(32 * 512, 128)
        self.wkv = linear(512, 128)
        self.wo_a = linear(64, 32 * 512)
        self.wo_b = linear(128, 64)
        self.window_calls = self.compress_calls = 0

    def _window_kv(self, x, frequencies, start):
        assert start == 0
        self.window_calls += 1
        kv = self.wkv(x)
        rotary(kv[..., -64:], frequencies)
        self.cache = kv[:, -32:].clone()
        positions = torch.arange(x.shape[1], device=x.device)[:, None] - torch.arange(
            31, -1, -1, device=x.device
        )
        ids = torch.where(positions >= 0, positions, -1).to(torch.int32)
        return kv, ids[None].expand(x.shape[0], -1, -1).contiguous()

    def _compress_kv(self, x, qr, start, offset):
        self.compress_calls += 1
        compressed = self.wkv(x[:, ::4])
        self.compressed_cache = compressed.clone()
        positions = torch.arange(x.shape[1], device=x.device) // 4 - 1
        ids = torch.where(positions >= 0, positions + offset, -1).to(torch.int32)
        return compressed, ids[None, :, None].expand(x.shape[0], -1, -1).contiguous()


records = []
with torch.inference_mode():
    attention = FusedSparseAttention()
    for batch, sequence, chunk, compressed in (
        (1, 129, 32, False),
        (1, 257, 64, True),
        (2, 65, 32, True),
    ):
        base = Base(sequence, compressed)
        original = NativeAttention(
            base, SimpleNamespace(apply_rotary_emb=rotary), attention
        )
        candidate = NativeAttention(
            base,
            SimpleNamespace(apply_rotary_emb=rotary),
            attention,
            prefill_chunk_rows=chunk,
        )
        x = torch.randn(batch, sequence, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        expected = original(x, 0)
        torch.cuda.synchronize()
        ring = base.cache.clone()
        comp = base.compressed_cache.clone() if compressed else None
        prior = (base.window_calls, base.compress_calls)
        actual = candidate(x, 0)
        torch.cuda.synchronize()
        assert (base.window_calls - prior[0], base.compress_calls - prior[1]) == (
            1,
            int(compressed),
        )
        assert torch.equal(base.cache, ring)
        if compressed:
            assert torch.equal(base.compressed_cache, comp)
        nmse = float(
            (actual.float() - expected.float()).square().sum()
            / expected.float().square().sum()
        )
        record = dict(
            batch=batch,
            tokens=sequence,
            chunk_rows=chunk,
            compressed=compressed,
            nmse=nmse,
            finite=bool(torch.isfinite(actual).all()),
            ring_cache_exact=True,
            source_updates_once=True,
            stats=candidate.query_chunk_stats(),
        )
        print(json.dumps(record), flush=True)
        assert record["finite"] and nmse < 1e-4
        # Warm compiled kernels first; measure allocation peaks in identical submodels.
        peaks = {}
        for label, fn in (("whole_queries", original), ("query_chunks", candidate)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            output = fn(x, 0)
            torch.cuda.synchronize()
            peaks[label] = torch.cuda.max_memory_allocated() - before
            del output
        record["additional_torch_peak_bytes"] = peaks
        records.append(record)
        Path("records/attention-query-chunks.json").write_text(
            json.dumps(
                dict(
                    records=records,
                    attention=attention.stats(),
                    scope="random small attention submodels with real fused attention; validates query/output tiling, logical position/ID slicing and one-time source/cache updates; no real-model quality or64K throughput claim",
                ),
                indent=2,
            )
            + "\n"
        )
