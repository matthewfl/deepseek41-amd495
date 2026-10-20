"""Released text target assembly using native storage and streamed experts.

One model per process, as required by the official module's global attention
state. The host supports native target execution, explicit mixed expert versions
and optional resident DSpark drafting. Accepted-token speculative scheduling is
not implemented yet. Independent request
contexts share one serialized owning-stream execution path.
The attention sequence adapts DeepSeek inference/model.py under the MIT license
retained in third_party/licenses/DeepSeek-MIT.txt.
"""

from contextlib import contextmanager, nullcontext
import functools
import hashlib
import importlib.util
import inspect
import json
import operator
from pathlib import Path
import sys
import threading
import torch
import torch.nn.functional as F
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding, NativeLinear
from ds41_vendor import DenseVendorCache, vendor_math
from ds41_routes import RouteJournal
from ds41_retention import RequestRetention
from ds41_promotion import NativePromotions
from ds41_sample_transactions import SampleTransactions
from ds41_contexts import ContextBank
from ds41_draft_attention import NativeDraftAttention
from ds41_expert_versions import (
    PrecisionManifest,
    PrecisionSnapshot,
    SnapshotExpertPool,
)
from ds41_transitions import VersionTransitions
from ds41_dense import (
    Bf16Dense,
    Bf16Head,
    GroupedOutputProjection,
    NativeGate,
    NativeRMSNorm,
)
from ds41_gpu_experts import CachedMoE, GpuExpertPool
import ds41_official_kernels as kernels


class F32Dense(torch.nn.Module):
    def __init__(self, weight, ops=None):
        super().__init__()
        self.register_buffer("weight", weight)
        self.ops = ops

    def forward(self, x):
        if self.ops is not None:
            return self.ops.f32_linear(x.contiguous(), self.weight)
        return F.linear(x, self.weight)


def native_hc_mixes(block, x, hc_fn, hc_scale, hc_base):
    """Original HC sequence with an explicitly ordered F32 projection."""
    x = x.flatten(2).float()
    rsqrt = block._native_control_ops.row_rsqrt(x.contiguous(), block.norm_eps)
    mixes = (
        block._native_control_ops.f32_linear(x.contiguous(), hc_fn.contiguous()) * rsqrt
    )
    split = getattr(block, "_native_hc_split", None) or kernels.hc_split_sinkhorn
    return split(
        mixes, hc_scale, hc_base, block.hc_mult, block.hc_sinkhorn_iters, block.hc_eps
    )


def ordered_hc_mixes(block, x, hc_fn, hc_scale, hc_base):
    value = x.flatten(2).float()
    normalization = torch.rsqrt(value.square().mean(-1, keepdim=True) + block.norm_eps)
    projected = block._ordered_hc.linear(value, hc_fn)
    if projected is None:
        projected = F.linear(value, hc_fn)
    split = getattr(block, "_native_hc_split", None) or kernels.hc_split_sinkhorn
    return split(
        projected * normalization,
        hc_scale,
        hc_base,
        block.hc_mult,
        block.hc_sinkhorn_iters,
        block.hc_eps,
    )


@contextmanager
def attention_chunk(helpers, length):
    """Per-position cross-layer state for nonzero-position target chunks.

    Shared cache tensors remain owned by the request. Index lists and candidate
    masks belong to individual positions until every consuming layer has run.
    """
    if hasattr(helpers, "_ds41_chunk_states"):
        raise RuntimeError("nested attention chunks are unsupported")
    helpers._ds41_chunk_states = [
        helpers.SharedAttentionRuntime() for _ in range(length)
    ]
    original_mixes = helpers.Block.hc_mixes
    norm_type = getattr(helpers, "RMSNorm", None)
    original_norm = None if norm_type is None else norm_type.forward

    def row_norm(norm, x):
        # Reduce.cuh may change its F32 statistics/rsqrt rounding with S even
        # for identical BF16 rows. Reproduce T1 arithmetic during verification.
        if x.ndim < 3 or x.shape[1] <= 1:
            return original_norm(norm, x)
        return torch.cat(
            [original_norm(norm, x[:, i : i + 1]) for i in range(x.shape[1])], dim=1
        )

    def row_mixes(block, x, *args):
        # BLAS may change accumulation order when the token batch changes.
        # Tiny F32 HC differences can cross FP4 rounding boundaries downstream.
        rows = [
            original_mixes(block, x[:, index : index + 1], *args)
            for index in range(x.shape[1])
        ]
        return tuple(
            torch.cat([row[index] for row in rows], dim=1) for index in range(3)
        )

    helpers.Block.hc_mixes = row_mixes
    if norm_type is not None:
        norm_type.forward = row_norm
    engram_type = getattr(helpers, "Engram", None)
    original_engram = None if engram_type is None else engram_type.forward

    def row_engram(engram, x, hash_ids, token_mask=None):
        # Engram's F32 gate reductions can select different trees for a token
        # batch and tip BF16 midpoints. Preserve the sequential equations in a
        # verification chunk just as HC mixes do; n-gram hashes are already causal.
        return torch.cat(
            [
                original_engram(
                    engram,
                    x[:, i : i + 1],
                    hash_ids[:, i : i + 1],
                    None if token_mask is None else token_mask[:, i : i + 1],
                )
                for i in range(x.shape[1])
            ],
            dim=1,
        )

    if engram_type is not None:
        engram_type.forward = row_engram
    try:
        yield
    finally:
        helpers.Block.hc_mixes = original_mixes
        if norm_type is not None:
            norm_type.forward = original_norm
        if engram_type is not None:
            engram_type.forward = original_engram
        del helpers._ds41_chunk_states
        helpers.shared_attn = helpers.SharedAttentionRuntime()


class NativeAttention(torch.nn.Module):
    """Official target attention sequence with native grouped output weights."""

    def __init__(
        self,
        base,
        helpers,
        attention=None,
        *,
        prefill_chunk_rows=0,
        attention_banks=None,
        batch_chunk_index=False,
    ):
        super().__init__()
        self.base, self.helpers = base, helpers
        self.sparse_attention = attention or kernels.sparse_attn
        self.attention_banks = attention_banks
        self.chunk_index = None
        if batch_chunk_index:
            from ds41_chunk_index import BatchedChunkIndexer

            self.chunk_index = BatchedChunkIndexer()
        self.prefill_chunk_rows = operator.index(prefill_chunk_rows)
        if not 0 <= self.prefill_chunk_rows <= 8192:
            raise ValueError("attention query chunk rows must be0..8192")
        self.prefill_chunk_calls = self.prefill_query_tiles = 0

    def _attend(self, q, window, compressed, indices):
        if compressed is not None and self.attention_banks is not None:
            return self.attention_banks(
                q,
                window,
                compressed,
                self.base.attn_sink,
                indices,
                self.base.softmax_scale,
            )
        kv = window if compressed is None else torch.cat((window, compressed), dim=1)
        return self.sparse_attention(
            q, kv, self.base.attn_sink, indices, self.base.softmax_scale
        )

    def _prefill_chunked(self, x, qr, frequencies):
        base = self.base
        b, s, _ = x.shape
        rd = base.rope_head_dim
        # Cache/source updates and index selection keep their full logical batch.
        # Only independent attention queries and their output projection are tiled.
        kv, indices = base._window_kv(x, frequencies, 0)
        compressed = None
        if base.compress_ratio:
            compressed, selected = base._compress_kv(x, qr, 0, kv.shape[1])
            # Initial prefill tiles reuse one combined bank; do not repeat the
            # full-prefix copy per tile when selected gathering is decode-only.
            kv = torch.cat([kv, compressed], dim=1)
            compressed = None
            indices = torch.cat([indices, selected], dim=-1)
        outputs = []
        for first in range(0, s, self.prefill_chunk_rows):
            end = min(s, first + self.prefill_chunk_rows)
            q = base.wq_b(qr[:, first:end]).unflatten(
                -1, (base.n_local_heads, base.head_dim)
            )
            local_freq = frequencies[first:end]
            self.helpers.apply_rotary_emb(q[..., -rd:], local_freq)
            output = self._attend(
                q.contiguous(),
                kv,
                compressed,
                indices[:, first:end].contiguous(),
            )
            self.helpers.apply_rotary_emb(output[..., -rd:], local_freq, True)
            output = base.wo_a(output.reshape(b, end - first, base.n_local_groups, -1))
            outputs.append(base.wo_b(output.flatten(2)))
            self.prefill_query_tiles += 1
        self.prefill_chunk_calls += 1
        return torch.cat(outputs, dim=1)

    def query_chunk_stats(self):
        return dict(
            rows=self.prefill_chunk_rows,
            calls=self.prefill_chunk_calls,
            tiles=self.prefill_query_tiles,
            chunk_index=None if self.chunk_index is None else self.chunk_index.stats(),
        )

    def forward(self, x, start_pos):
        base = self.base
        b, s, _ = x.shape
        frequencies = base.freqs_cis[start_pos : start_pos + s]
        rd = base.rope_head_dim
        qr = base.q_norm(base.wq_a(x))
        if start_pos == 0 and self.prefill_chunk_rows and s > self.prefill_chunk_rows:
            return self._prefill_chunked(x, qr, frequencies)
        q = base.wq_b(qr).unflatten(-1, (base.n_local_heads, base.head_dim))
        self.helpers.apply_rotary_emb(q[..., -rd:], frequencies)
        if start_pos and s > 1:
            states = getattr(self.helpers, "_ds41_chunk_states", None)
            if states is None or len(states) != s:
                raise RuntimeError("chunk attention requires per-position shared state")
            # Batch the large projections, but update the ring/compressor in
            # position order. Attend before another row overwrites a ring slot.
            kv_rows = base.kv_norm(base.wkv(x))
            self.helpers.apply_rotary_emb(kv_rows[..., -rd:], frequencies)
            kernels.act_quant(kv_rows, 32, "ue8m0", torch.float8_e8m0fnu, True)
            prepared_index = self.chunk_index is not None and self.chunk_index.prepare(
                base, self.helpers, states, x, qr, start_pos
            )
            outputs = []
            for index in range(s):
                position = start_pos + index
                self.helpers.shared_attn = states[index]
                base.window_kv_cache[:b, position % base.window_size] = kv_rows[
                    :, index
                ]
                kv = base.window_kv_cache[:b]
                indices = self.helpers.get_window_topk_idxs(
                    base.window_size, b, 1, position
                ).to(q.device)
                compressed = None
                if base.compress_ratio:
                    if prepared_index:
                        compressed = states[index].compress_kv[:b, : position + 1]
                        selected = states[index].topk_idxs
                    else:
                        compressed, selected = base._compress_kv(
                            x[:, index : index + 1],
                            qr[:, index : index + 1],
                            position,
                            kv.shape[1],
                        )
                    indices = torch.cat([indices, selected], dim=-1)
                outputs.append(
                    self._attend(
                        q[:, index : index + 1],
                        kv,
                        compressed,
                        indices,
                    )
                )
            output = torch.cat(outputs, dim=1)
        else:
            kv, indices = base._window_kv(x, frequencies, start_pos)
            compressed = None
            if base.compress_ratio:
                compressed, selected = base._compress_kv(x, qr, start_pos, kv.shape[1])
                indices = torch.cat([indices, selected], dim=-1)
            output = self._attend(q, kv, compressed, indices)
        self.helpers.apply_rotary_emb(output[..., -rd:], frequencies, True)
        # GroupedOutputProjection performs the original block32 activation
        # quantization internally; no extra BF16 weight expansion is needed.
        output = base.wo_a(output.reshape(b, s, base.n_local_groups, -1))
        return base.wo_b(output.flatten(2))


@contextmanager
def _skeleton(module):
    """Materialize real runtime buffers while keeping large weights on meta."""
    originals = {}

    def meta(original):
        @functools.wraps(original)
        def initialize(self, *args, **kwargs):
            with torch.device("meta"):
                original(self, *args, **kwargs)

        return initialize

    for cls in (
        module.Linear,
        module.ParallelEmbedding,
        module.ParallelEngramEmbedding,
        module.ParallelHead,
        module.Gate,
    ):
        originals[cls] = cls.__init__
        cls.__init__ = meta(cls.__init__)
    originals[module.MoE] = module.MoE.__init__

    def sparse_moe(self, layer_id, args):
        torch.nn.Module.__init__(self)
        self.dim = args.dim
        self.layer_id = layer_id
        self.gate = module.Gate(layer_id, args)
        self.shared_experts = module.Expert(
            args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit
        )
        # Routed weights belong to the GPU expert pool, not 15,360 modules.
        self.experts = torch.nn.ModuleList()

    module.MoE.__init__ = sparse_moe
    try:
        yield
    finally:
        for cls, original in originals.items():
            cls.__init__ = original


def _replace(root, path, value):
    parent, name = path.rsplit(".", 1) if "." in path else ("", path)
    target = root.get_submodule(parent) if parent else root
    setattr(target, name, value)


class TargetRuntime:
    def __init__(
        self,
        catalog,
        *,
        max_context=128,
        dense_budget=16 << 30,
        expert_budget=8 << 30,
        cpu_expert_budget=256 << 20,
        expert_io_workers=4,
        expert_prefetch_limit=8,
        compiled_math=False,
        fused_hc=False,
        native_hc_split=False,
        context_budget=256 << 20,
        sidecars=None,
        sample_bank=None,
        route_journal=None,
        retention_policy=None,
        native_promotions=False,
        native_linear_kernel="reference",
        dense_vendor_budget=0,
        grouped_decode_budget=0,
        grouped_decode_mode="autotune",
        dense_decode=False,
        dense_vendor_grouped=False,
        bulk_prefill_gemm=False,
        fused_sparse_attention=False,
        selected_kv=False,
        batched_chunk_index=False,
        batched_engram=False,
        indexer_workspace=0,
        stable_index_ties=False,
        fused_index_scores=False,
        suffix_prefill=False,
        dense_prefill_chunk_rows=128,
        attention_prefill_chunk_rows=0,
        expert_vendor_workspace=0,
        expert_vendor_grouped=False,
        dense_vendor_prefill_only=True,
        deterministic_math=False,
        stable_routing=False,
        ordered_hc=False,
        mtp=False,
        progress=None,
    ):
        expert_io_workers = operator.index(expert_io_workers)
        expert_prefetch_limit = operator.index(expert_prefetch_limit)
        if not (1 <= expert_io_workers <= 32 and 1 <= expert_prefetch_limit <= 32):
            raise ValueError("expert IO workers and prefetch limit must be1..32")
        if native_linear_kernel not in (
            "reference",
            "fp8_tiled",
            "mxfp4_q8",
            "fp4_integer",
            "fp4_integer_fp8_tiled",
            "fp4_integer_fp8_vector",
        ):
            raise ValueError("unknown native linear kernel")
        if route_journal is not None and not isinstance(route_journal, RouteJournal):
            raise ValueError("RouteJournal instance required")
        if retention_policy is not None and (
            not isinstance(retention_policy, RequestRetention)
            or route_journal is None
            or retention_policy.last_ordinal != -1
            or retention_policy.requests
        ):
            raise ValueError("request retention requires a policy and RouteJournal")
        if type(native_promotions) is not bool or (
            native_promotions and (retention_policy is None or sidecars is None)
        ):
            raise ValueError("native promotions require retention and a sidecar store")
        if type(stable_routing) is not bool or (stable_routing and compiled_math):
            raise ValueError("stable routing requires boolean/uncompiled execution")
        self.stable_routing = stable_routing
        indexer_workspace = operator.index(indexer_workspace)
        if indexer_workspace and (
            compiled_math or not 16 << 20 <= indexer_workspace <= 4 << 30
        ):
            raise ValueError(
                "indexer workspace requires 16..4096 MiB and uncompiled control"
            )
        attention_prefill_chunk_rows = operator.index(attention_prefill_chunk_rows)
        if not 0 <= attention_prefill_chunk_rows <= 8192 or (
            attention_prefill_chunk_rows and compiled_math
        ):
            raise ValueError(
                "attention query chunks require0..8192rows and uncompiled host control"
            )
        if type(fused_hc) is not bool or (fused_hc and compiled_math):
            raise ValueError(
                "fused HC requires boolean opt-in and separate host control"
            )
        if type(native_hc_split) is not bool or (
            native_hc_split
            and (compiled_math or not (ordered_hc or deterministic_math))
        ):
            raise ValueError(
                "native HC split requires ordered/deterministic HC and separate host control"
            )
        self.hc_split = None
        self.native_hc_split_enabled = False
        self.fused_hc = None
        self.fused_hc_enabled = False
        if type(stable_index_ties) is not bool or (
            stable_index_ties and (not indexer_workspace or compiled_math)
        ):
            raise ValueError(
                "stable index ties require bounded index scoring and separate host control"
            )
        if type(fused_index_scores) is not bool or (
            fused_index_scores and (not indexer_workspace or compiled_math)
        ):
            raise ValueError(
                "fused index scores require bounded scoring and separate control"
            )
        self.index_score_backend = None
        self.fused_index_scores = False
        self.index_selector = None
        self.stable_index_ties = False
        self.query_indexers = []
        if type(batched_chunk_index) is not bool or (
            batched_chunk_index and (not stable_index_ties or not fused_index_scores)
        ):
            raise ValueError(
                "batched chunk indexing requires fused scores and stable index ties"
            )
        self.batched_chunk_index = batched_chunk_index
        if type(suffix_prefill) is not bool or (
            suffix_prefill and (not indexer_workspace or compiled_math)
        ):
            raise ValueError(
                "suffix prefill requires bounded index scoring and uncompiled execution"
            )
        self.suffix_prefill = None
        self.dense_prefill_chunk_rows = operator.index(dense_prefill_chunk_rows)
        if (
            not 1
            <= self.dense_prefill_chunk_rows
            <= (8192 if bulk_prefill_gemm else 128)
        ):
            raise ValueError("large dense chunks require explicit bulk prefill")
        if type(batched_engram) is not bool:
            raise ValueError("batched_engram must be boolean")
        if type(fused_sparse_attention) is not bool or (
            fused_sparse_attention and compiled_math
        ):
            raise ValueError(
                "fused sparse attention requires boolean/uncompiled control"
            )
        self.fused_attention = None
        if fused_sparse_attention:
            from ds41_attention import FusedSparseAttention

            self.fused_attention = FusedSparseAttention()
        if type(selected_kv) is not bool or (
            selected_kv and not fused_sparse_attention
        ):
            raise ValueError("selected KV gathering requires fused sparse attention")
        self.gathered_attention = None
        if selected_kv:
            from ds41_attention_banks import GatheredKVAttention

            self.gathered_attention = GatheredKVAttention(
                attention=self.fused_attention
            )
        if type(ordered_hc) is not bool or (
            ordered_hc and (not stable_routing or compiled_math or deterministic_math)
        ):
            raise ValueError(
                "ordered HC requires stable source routing and uncompiled source control math"
            )
        self.ordered_hc_enabled = ordered_hc
        self.hc_projection = None
        if mtp and compiled_math:
            raise ValueError(
                "native DSpark currently requires uncompiled reference math"
            )
        if compiled_math and native_linear_kernel != "reference":
            raise ValueError(
                "compiled regions currently require reference native kernels"
            )
        self.native_linear_kernel = "reference"
        grouped_decode_budget = operator.index(grouped_decode_budget)
        if type(dense_decode) is not bool or (
            dense_decode
            and (not grouped_decode_budget or grouped_decode_mode != "autotune")
        ):
            raise ValueError("dense decode requires a grouped cache with autotuning")
        if (
            not 0 <= grouped_decode_budget <= 16 << 30
            or grouped_decode_mode not in ("autotune", "bmm", "compiled")
            or (grouped_decode_budget and compiled_math)
        ):
            raise ValueError(
                "grouped decode requires0..16GiB budget, supported mode and separate host control"
            )
        self.grouped_decode = None
        self.dense_vendor = None
        if type(dense_vendor_prefill_only) is not bool:
            raise ValueError("dense_vendor_prefill_only must be boolean")
        self.dense_vendor_prefill_only = dense_vendor_prefill_only
        if type(bulk_prefill_gemm) is not bool or (
            bulk_prefill_gemm
            and (
                not stable_routing
                or compiled_math
                or not dense_vendor_prefill_only
                or dense_vendor_grouped
                or expert_vendor_grouped
            )
        ):
            raise ValueError(
                "bulk prefill requires stable routing, prefill-only uncompiled control and ungrouped GEMMs"
            )
        self.bulk_prefill_gemm = bulk_prefill_gemm
        if type(deterministic_math) is not bool:
            raise ValueError("deterministic_math must be boolean")
        self.deterministic_math = deterministic_math
        if deterministic_math and compiled_math:
            raise ValueError(
                "deterministic control profile is not qualified with compiled math"
            )
        if type(expert_vendor_grouped) is not bool or (
            expert_vendor_grouped and not expert_vendor_workspace
        ):
            raise ValueError("grouped expert execution requires admitted workspace")
        expert_vendor_workspace = operator.index(expert_vendor_workspace)
        if expert_vendor_workspace < 0 or (expert_vendor_workspace and compiled_math):
            raise ValueError(
                "expert vendor workspace must be nonnegative and requires uncompiled native execution"
            )
        dense_vendor_budget = operator.index(dense_vendor_budget)
        if dense_vendor_budget < 0:
            raise ValueError("negative vendor dense budget")
        if type(dense_vendor_grouped) is not bool:
            raise ValueError("grouped dense vendor mode must be boolean")
        self.dense_vendor_grouped = dense_vendor_grouped
        if dense_vendor_grouped and not dense_vendor_prefill_only:
            raise ValueError("grouped dense projection is prefill-only")
        if (
            dense_vendor_budget
            and not deterministic_math
            and not dense_vendor_grouped
            and not bulk_prefill_gemm
        ):
            raise ValueError("vendor cache requires deterministic_math=True")
        if dense_vendor_budget and mtp and not dense_vendor_prefill_only:
            raise ValueError(
                "vendor dense GEMM is not qualified for speculative verification"
            )
        if dense_vendor_budget and compiled_math:
            raise ValueError("vendor dense cache is not qualified with compiled math")
        self._call_lock = threading.RLock()
        self._closed = False
        self.mtp_enabled = bool(mtp)
        self.mtp_pool = None
        self._mtp_pins = []
        self.mtp_routed_bytes = 0
        self._contexts = None
        self._transactions = {}
        self.sample_bank = sample_bank
        self.sample_transactions = (
            SampleTransactions(sample_bank) if sample_bank is not None else None
        )
        self.route_journal = route_journal
        self.retention_policy = retention_policy
        self.precision_manifest = PrecisionManifest()
        self.precision_transitions = None
        self.native_promotions = None
        self.local_refinements = None
        self.local_initial_tiers = None
        self._expert_view = None
        self.last_precision_epoch = None
        self._state = []
        self.position = 0
        self._failed = False
        self.checkpoint = NativeCheckpoint(catalog)
        self.device = torch.cuda.current_device()
        self._stream = torch.cuda.current_stream(self.device).cuda_stream
        self.disk_embeddings = []
        self.engram_prefetch = None
        self.model = None
        self.pool = None
        self.dense_budget = dense_budget
        self.dense_bytes = 0
        self.loaded_tensors = 0
        self.progress = progress or (lambda message: None)
        root = Path(self.checkpoint.metadata["source_root"])
        sys.path.insert(0, str(root / "inference"))
        sys.modules["kernel"] = kernels
        spec = importlib.util.spec_from_file_location(
            "ds41_official_target_runtime", root / "inference/model.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.helpers = module
        self._compiled_math = None
        self.compiled_math_enabled = False
        self.compiled_regions = ()
        self._eager_math = {
            (cls, name): getattr(cls, name)
            for cls, name in (
                (module.RMSNorm, "forward"),
                (module.Expert, "forward"),
                (module.Block, "hc_mixes"),
                (module.Block, "hc_pre"),
                (module.Block, "hc_post"),
            )
        }
        config = json.loads((root / "inference/config.json").read_text())
        # Explicit first-stage text target. No silent attempt to run draft or
        # vision paths whose state/scheduling has not yet been integrated.
        config.update(
            max_seq_len=max_context,
            max_batch_size=1,
            temperature=0,
            vision_n_layers=0,
        )
        if not mtp:
            config.update(dspark_block_size=0, dspark_target_layer_ids=())
        self.args = module.ModelArgs(**config)
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        try:
            if route_journal is not None:
                route_journal.bind_source(self.checkpoint.metadata["source_identity"])
            if route_journal is not None and (
                route_journal.layers != self.args.n_layers
                or route_journal.experts != self.args.n_routed_experts
                or route_journal.topk != self.args.n_activated_experts
            ):
                raise ValueError("route journal geometry differs from checkpoint")
            self.progress("constructing official target skeleton and runtime buffers")
            with torch.cuda.device(self.device), torch.device(
                f"cuda:{self.device}"
            ), module.set_dtype(torch.bfloat16), _skeleton(module):
                self.model = module.Transformer(self.args, self.tokenizer)
                # Capture runtime buffers before native weights become buffers;
                # cloning named_buffers after binding would duplicate the model.
                self._state = [
                    (value, value.clone()) for _, value in self.model.named_buffers()
                ]
            # Break constructor aliases before replacing the main head module;
            # restore them after native binding, without duplicate source reads.
            for layer in self.model.mtp:
                layer.embed = None
                layer.head = None
            self.pool = GpuExpertPool(
                self.checkpoint,
                gpu_budget=expert_budget,
                cpu_budget=cpu_expert_budget,
                workers=expert_io_workers,
                prefetch_limit=expert_prefetch_limit,
                sidecars=sidecars,
                vendor_workspace=expert_vendor_workspace,
                vendor_grouped=expert_vendor_grouped,
            )
            self.pool.ops.selected_kv_identity = (
                None
                if self.gathered_attention is None
                else self.gathered_attention.identity
            )
            self._expert_view = SnapshotExpertPool(self.pool)
            self.pool.ops.chunk_control_identity = dict(
                mode="row_hc_engram_and_rms",
                version=3,
                implementation_sha256=hashlib.sha256(
                    inspect.getsource(attention_chunk).encode()
                ).hexdigest(),
            )
            self.pool.ops.batched_chunk_index_identity = (
                dict(
                    mode="ratio1_causal_chunk_index",
                    max_rows=16,
                    implementation_sha256=hashlib.sha256(
                        (Path(__file__).parent / "ds41_chunk_index.py").read_bytes()
                    ).hexdigest(),
                    indexer_sha256=hashlib.sha256(
                        (Path(__file__).parent / "ds41_indexer.py").read_bytes()
                    ).hexdigest(),
                )
                if self.batched_chunk_index
                else None
            )
            if sidecars is not None:
                self.precision_transitions = VersionTransitions(
                    self.pool, self.precision_manifest
                )
            if native_promotions:
                self.native_promotions = NativePromotions(
                    self.retention_policy,
                    self.precision_manifest,
                    self.precision_transitions,
                )
            # Replace disk tables before enumerating parameters: these arrays
            # must never be admitted as resident tensors.
            if ordered_hc:
                from ds41_hc import OrderedHCProjection

                self.hc_projection = OrderedHCProjection(self.pool.ops)
                module.Block.hc_mixes = ordered_hc_mixes
                self._eager_math[(module.Block, "hc_mixes")] = ordered_hc_mixes
                for block in list(self.model.layers) + list(self.model.mtp):
                    block._ordered_hc = self.hc_projection
            for layer in self.model.layers:
                if layer.engram is not None:
                    disk = DiskEngramEmbedding(
                        self.checkpoint,
                        f"layers.{layer.layer_id}.engram.embed",
                        batched_rows=batched_engram,
                        workers=32 if batched_engram else 4,
                        max_indices=(
                            min(4 << 20, max(4096, max_context * 24))
                            if batched_engram
                            else 4096
                        ),
                    )
                    layer.engram.embed = disk
                    self.disk_embeddings.append(disk)
            for name, child in list(self.model.named_modules()):
                if not isinstance(child, module.Linear):
                    continue
                if child.bias is not None:
                    raise NotImplementedError("biased native linear adapter")
                prefix = name
                info = self.checkpoint.info(prefix + ".weight")
                self.progress("loading " + prefix)
                if info["dtype"] in ("I8", "F8_E4M3"):
                    amount = (
                        info["bytes"] + self.checkpoint.info(prefix + ".scale")["bytes"]
                    )
                    self._admit(amount)
                    value = self.checkpoint.linear(prefix, max_bytes=amount)
                    self.dense_bytes += amount
                    self.loaded_tensors += 2
                    if name.endswith(".wo_a"):
                        attention = self.model.get_submodule(name.rsplit(".", 1)[0])
                        value = GroupedOutputProjection(value, attention.n_local_groups)
                elif info["dtype"] == "BF16":
                    value = Bf16Dense(
                        self._tensor(prefix + ".weight"),
                        output_dtype=child.weight.dtype,
                    )
                elif info["dtype"] == "F32":
                    if child.weight.dtype != torch.float32:
                        raise ValueError("unexpected F32 linear arithmetic contract")
                    value = F32Dense(
                        self._tensor(prefix + ".weight"),
                        self.pool.ops if deterministic_math else None,
                    )
                else:
                    raise ValueError("unsupported native dense dtype: " + info["dtype"])
                _replace(self.model, name, value)
            for name, child in list(self.model.named_modules()):
                if isinstance(child, module.ParallelHead):
                    _replace(self.model, name, Bf16Head(self._tensor(name + ".weight")))
            for name, parameter in list(self.model.named_parameters()):
                tensor = self._tensor(name)
                if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                    raise ValueError("native parameter contract mismatch: " + name)
                _replace(
                    self.model, name, torch.nn.Parameter(tensor, requires_grad=False)
                )
            if deterministic_math:
                for name, child in list(self.model.named_modules()):
                    if isinstance(child, module.RMSNorm):
                        _replace(
                            self.model, name, NativeRMSNorm(child, ops=self.pool.ops)
                        )
                module.Block.hc_mixes = native_hc_mixes
                self._eager_math[(module.Block, "hc_mixes")] = native_hc_mixes
                for block in list(self.model.layers) + list(self.model.mtp):
                    block._native_control_ops = self.pool.ops
            for layer in self.model.layers:
                original = layer.ffn
                layer.ffn = CachedMoE(
                    (
                        NativeGate(
                            original.gate,
                            ops=self.pool.ops,
                            source_projection=not deterministic_math,
                            pairwise_normalization=deterministic_math,
                        )
                        if deterministic_math or stable_routing
                        else original.gate
                    ),
                    original.shared_experts,
                    self._expert_view,
                    family="main",
                    layer=layer.layer_id,
                    dim=self.args.dim,
                )
                layer.attn = NativeAttention(
                    layer.attn,
                    module,
                    self.fused_attention,
                    prefill_chunk_rows=attention_prefill_chunk_rows,
                    attention_banks=self.gathered_attention,
                    batch_chunk_index=self.batched_chunk_index,
                )
                if indexer_workspace and layer.attn.base.indexer is not None:
                    from ds41_indexer import QueryTiledIndexer

                    indexer = layer.attn.base.indexer
                    scorer = QueryTiledIndexer(
                        indexer, module, workspace_bytes=indexer_workspace
                    )
                    indexer.forward = scorer
                    self.query_indexers.append(scorer)
            if self.mtp_enabled:
                keys = [
                    ("mtp", stage, expert)
                    for stage in range(self.args.n_mtp_layers)
                    for expert in range(self.args.dspark_n_routed_experts)
                ]
                self.mtp_routed_bytes = sum(self.pool._bytes(key) for key in keys)
                self.mtp_pool = GpuExpertPool(
                    self.checkpoint,
                    gpu_budget=self.mtp_routed_bytes,
                    cpu_budget=64 << 20,
                    prefetch_limit=2,
                )
                for stage, layer in enumerate(self.model.mtp):
                    original = layer.ffn
                    layer.ffn = CachedMoE(
                        (
                            NativeGate(
                                original.gate,
                                ops=self.mtp_pool.ops,
                                source_projection=not deterministic_math,
                                pairwise_normalization=deterministic_math,
                            )
                            if deterministic_math or stable_routing
                            else original.gate
                        ),
                        original.shared_experts,
                        self.mtp_pool,
                        family="mtp",
                        layer=stage,
                        dim=self.args.dim,
                    )
                    layer.attn = NativeDraftAttention(layer.attn, module)
                    layer.embed = self.model.embed
                    layer.head = self.model.head
                free, _ = torch.cuda.mem_get_info(self.device)
                if free < self.mtp_routed_bytes + (2 << 30):
                    raise MemoryError(
                        "insufficient GPU headroom for resident native MTP experts"
                    )
                for index, key in enumerate(keys):
                    self.mtp_pool.prefetch(keys[index : index + 2])
                    self._mtp_pins.append(self.mtp_pool.acquire(key))
                self.mtp_pool.cpu.set_budget(0)
            # Check every reachable tensor, not only named Parameters: native
            # storage modules deliberately register immutable buffers.
            for name, tensor in list(self.model.named_parameters()) + list(
                self.model.named_buffers()
            ):
                if tensor.device.type == "meta":
                    raise RuntimeError("unmaterialized model tensor: " + name)
            # Bind only mutable execution buffers. Rotary/hash constants and
            # native weight buffers remain shared between every request.
            mutable = {
                "cache",
                "kv_state",
                "score_state",
                "k_cache",
                "window_kv_cache",
                "compress_kv_cache",
            }
            initial_by_id = {id(value): initial for value, initial in self._state}
            slots = []
            for child in self.model.modules():
                for name, value in child._buffers.items():
                    if (
                        name in mutable
                        and value is not None
                        and id(value) in initial_by_id
                    ):
                        slots.append((child, name, initial_by_id[id(value)]))
            self._contexts = ContextBank(slots, budget=context_budget)
            self.model.eval()
            if suffix_prefill:
                from ds41_suffix_prefill import SuffixPrefill

                self.suffix_prefill = SuffixPrefill(
                    self.model, module, self.args, self._expert_view
                )
                self.model.forward = self.suffix_prefill
            if dense_vendor_budget:
                self.set_dense_vendor_budget(dense_vendor_budget)
            if native_linear_kernel != "reference":
                self.set_native_linear_kernel(native_linear_kernel)
            if compiled_math:
                self.set_compiled_math(True)
            if fused_hc:
                self.set_fused_hc(True)
            if stable_index_ties:
                self.set_stable_index_ties(True)
            if native_hc_split:
                self.set_native_hc_split(True)
            if fused_index_scores:
                self.set_fused_index_scores(True)
            if grouped_decode_budget:
                self.set_grouped_decode_budget(
                    grouped_decode_budget, mode=grouped_decode_mode, dense=dense_decode
                )
            torch.cuda.empty_cache()
            self.progress(
                f"target loaded: {self.dense_bytes} native dense payload bytes"
            )
        except BaseException:
            self.close()
            raise

    def _admit(self, amount):
        if amount < 0 or self.dense_bytes + amount > self.dense_budget:
            raise MemoryError("native dense budget exceeded")

    def _tensor(self, name):
        info = self.checkpoint.info(name)
        self._admit(info["bytes"])
        tensor = self.checkpoint.tensor(name, max_bytes=info["bytes"])
        self.dense_bytes += info["bytes"]
        self.loaded_tensors += 1
        return tensor

    def _check_context(self):
        if self._closed:
            raise RuntimeError("target runtime is closed")
        if torch.cuda.current_stream(self.device).cuda_stream != self._stream:
            raise RuntimeError("initial target runner requires its owning CUDA stream")

    def assign_experimental_external_base(
        self, *, workers=8, progress=None, reuse_source_verification=True
    ):
        """Cold-start explicit unqualified release assignment; never a default."""
        from concurrent.futures import ThreadPoolExecutor
        from ds41_external_base import ExternalCompactStore, RELEASE_CODEC
        from ds41_expert_versions import ExpertVersion

        workers = operator.index(workers)
        with self._call_lock:
            self._check_context()
            if (
                not 1 <= workers <= 32
                or self.compiled_math_enabled
                or self._contexts.saved
                or self.position
                or self._failed
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise ValueError(
                    "external base assignment requires a cold uncompiled runtime"
                )
            store = self.pool.sidecars
            if not isinstance(store, ExternalCompactStore):
                raise ValueError("explicit external compact store required")
            versions = store.load_manifest()
            from ds41_source_proof import (
                capture_source_state,
                version_identity,
                proof_matches,
                proof_bytes,
            )

            if type(reuse_source_verification) is not bool:
                raise ValueError("verification cache selection must be boolean")
            before = capture_source_state(self.checkpoint.catalog)
            identity = version_identity(versions)
            proof_path = store.root / "native-verification.json"
            reused = reuse_source_verification and proof_matches(
                proof_path, before, identity, len(versions)
            )
            if before["source_identity"] != self.checkpoint.metadata["source_identity"]:
                raise ValueError("source catalog identity changed")
            if reused:
                after = capture_source_state(self.checkpoint.catalog)
                if before != after:
                    raise ValueError(
                        "source changed while restoring verification proof"
                    )
                if progress is not None:
                    progress(len(versions), len(versions))
            else:
                # A fresh reader/cache prevents an old ready CPU blob or an
                # old open file from accidentally satisfying revalidation.
                verifier = NativeCheckpoint(self.checkpoint.catalog)
                cache = verifier.store.cache(512 << 20, workers=workers)

                def verify(key):
                    pending = cache.request(key)
                    source = None
                    try:
                        source = pending.result()
                        part = source.part("w1", "weight")
                        if (
                            part.metadata["sha256_scope"] != "expert"
                            or part.metadata["source_identity"]
                            != before["source_identity"]
                        ):
                            raise ValueError(
                                "canonical expert verification identity mismatch"
                            )
                        return part.metadata["sha256"]
                    finally:
                        if source is not None:
                            source.close()
                        pending.close()

                try:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        for first in range(0, len(versions), 16):
                            batch = versions[first : first + 16]
                            hashes = list(executor.map(verify, [v.key for v in batch]))
                            if any(
                                h != v.artifact.source_sha256
                                for h, v in zip(hashes, batch)
                            ):
                                raise ValueError(
                                    "external base canonical source hash mismatch"
                                )
                            if progress is not None and (first + len(batch)) % 384 == 0:
                                progress(first + len(batch), len(versions))
                finally:
                    cache.close()
                    verifier.close()
                after = capture_source_state(self.checkpoint.catalog)
                store._atomic(
                    proof_path,
                    proof_bytes(before, after, identity, len(versions)),
                    immutable=False,
                )
            self.pool._source_hashes.update(
                {v.key: v.artifact.source_sha256 for v in versions}
            )
            if not self.precision_manifest.publish_many(
                (v, ExpertVersion(v.key)) for v in versions
            ):
                raise RuntimeError("precision changed during external base assignment")
            self._external_base_provenance = dict(
                release=str(store.header.path.resolve()),
                codec=RELEASE_CODEC,
                experts=len(versions),
                source_verification_reused=reused,
                quality_approved=False,
                epoch=self.precision_manifest.epoch,
            )
            return self._external_base_provenance.copy()

    def set_engram_prefetch(self, budget=512 << 20, *, min_tokens=1024):
        """Bind request-scoped raw-row lookahead only at a clean boundary."""
        budget = operator.index(budget)
        if not 0 <= budget <= 1 << 30:
            raise ValueError("Engram prefetch budget must be0..1024MiB")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
                or getattr(getattr(self, "engram_prefetch", None), "active", False)
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing Engram prefetch"
                )
            replacement = None
            if budget:
                from ds41_engram_prefetch import EngramPrefetch

                if self.model.engram_hash is None:
                    raise RuntimeError("Engram prefetch requires hash state")
                disks = {
                    layer: self.model.layers[layer].engram.embed
                    for layer in self.args.engram_layer_ids
                }
                replacement = EngramPrefetch(
                    self.model.engram_hash, disks, budget=budget, min_tokens=min_tokens
                )
            previous = getattr(self, "engram_prefetch", None)
            self.engram_prefetch = replacement
            if previous is not None:
                previous.close()

    def set_router_projection(self, mode=None, *, rows=128, workspace=64 << 20):
        """Prepare/bind a fixed router only when all request contexts are clean."""
        rows, workspace = operator.index(rows), operator.index(workspace)
        if (
            mode not in (None, "f32", "bf16_triton")
            or rows not in (32, 64, 128, 256)
            or not 0 <= workspace <= 512 << 20
        ):
            raise ValueError("invalid fixed router projection configuration")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset all contexts and finish checkpoints before changing router projection"
                )
            if self.compiled_math_enabled:
                raise RuntimeError(
                    "fixed router projection requires separate host control"
                )
            gates = [
                child for child in self.model.modules() if isinstance(child, NativeGate)
            ]
            previous = getattr(self, "router_projection", None)
            if any(
                getattr(gate, "fixed_projection", None) is not None
                and getattr(gate, "fixed_projection", None) is not previous
                for gate in gates
            ):
                raise RuntimeError("router projection is not owned by this runtime")
            replacement = None
            identity = None
            if mode is not None:
                if not gates:
                    raise RuntimeError(
                        "fixed router projection requires NativeGate adapters"
                    )
                from ds41_f32_projection import FixedF32Projection

                replacement = FixedF32Projection(
                    mode=mode, rows=rows, workspace=workspace
                )
                replacement.prepare([gate.base.weight for gate in gates])
                identity = json.loads(json.dumps(replacement.identity))
                identity["gate_adapter_sha256"] = hashlib.sha256(
                    inspect.getsource(NativeGate.forward).encode()
                ).hexdigest()
                identity["pairwise_normalization"] = sorted(
                    {gate.pairwise_normalization for gate in gates}
                )
            # Warm/compile/provenance errors above cannot partially publish.
            for gate in gates:
                gate.fixed_projection = replacement
            self.router_projection = replacement
            self.pool.ops.router_projection_identity = identity

    def enable_routed_wmma(
        self,
        *,
        chunk_rows=8192,
        small_batches=False,
        decode=True,
        small_gemv=False,
        fp4_decode="scalar",
        stream_groups=0,
    ):
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset all contexts and finish checkpoints before changing routed execution"
                )
            if self.compiled_math_enabled:
                raise RuntimeError(
                    "grouped routed execution requires separate host control"
                )
            stream_groups = operator.index(stream_groups)
            if not 0 <= stream_groups <= 32:
                raise ValueError("streamed expert group size must be0..32")
            self.pool.enable_routed_wmma(
                chunk_rows=chunk_rows,
                small_batches=small_batches,
                decode=decode,
                small_gemv=small_gemv,
                fp4_decode=fp4_decode,
                stream_groups=stream_groups,
            )
            wmma = getattr(self.pool, "routed_wmma", None)
            gemv = getattr(self.pool, "routed_gemv", None)
            self.pool.ops.routed_execution_identity = dict(
                mode="packed_routed",
                small_batches=small_batches,
                small_gemv=small_gemv,
                fp4_decode=fp4_decode,
                decode="gemv" if decode else ("wmma" if small_batches else "legacy"),
                chunk_rows=chunk_rows,
                wmma_library_sha256=(
                    hashlib.sha256(Path(wmma.library._name).read_bytes()).hexdigest()
                    if wmma is not None
                    else None
                ),
                gemv_library_sha256=(
                    hashlib.sha256(Path(gemv.library._name).read_bytes()).hexdigest()
                    if gemv is not None
                    else None
                ),
            )

            if stream_groups:
                self.pool.ops.routed_execution_identity["stream_groups"] = stream_groups

    def native_kernel_stats(self):
        return dict(
            compressor_projection=(
                None
                if getattr(self, "compressor_projection", None) is None
                else self.compressor_projection.stats()
            ),
            chunk_control=getattr(self.pool.ops, "chunk_control_identity", None),
            routed_execution=getattr(self.pool.ops, "routed_execution_identity", None),
            router_projection=(
                None
                if getattr(self, "router_projection", None) is None
                else self.router_projection.stats()
            ),
            grouped_decode=(
                None if self.grouped_decode is None else self.grouped_decode.stats()
            ),
            hc_split=dict(
                enabled=self.native_hc_split_enabled,
                operator=None if self.hc_split is None else self.hc_split.stats(),
            ),
            index_scores=dict(
                enabled=self.fused_index_scores,
                operator=(
                    None
                    if self.index_score_backend is None
                    else self.index_score_backend.stats()
                ),
            ),
            index_selector=dict(
                enabled=self.stable_index_ties,
                operator=(
                    None if self.index_selector is None else self.index_selector.stats()
                ),
            ),
            fused_hc=dict(
                enabled=self.fused_hc_enabled,
                operator=None if self.fused_hc is None else self.fused_hc.stats(),
            ),
            engram_prefetch=(
                None if self.engram_prefetch is None else self.engram_prefetch.stats()
            ),
            external_base=getattr(self, "_external_base_provenance", None),
            attention_query_chunks=[
                layer.attn.query_chunk_stats() for layer in self.model.layers
            ],
            dense=self.checkpoint.native_kernel_stats(),
            experts=self.pool.ops.kernel_stats(),
            routed_wmma=dict(
                enabled=self.pool.routed_wmma is not None,
                batches=self.pool.routed_batches,
                small_batches=self.pool.routed_small_batches,
                small_gemv=self.pool.routed_small_gemv,
                fp4_decode=(
                    None
                    if self.pool.routed_wmma is None
                    else self.pool.routed_wmma.fp4_decode
                ),
                small_gemv_batches=self.pool.routed_small_gemv_batches,
                small_batch_calls=self.pool.routed_small_batch_calls,
                decode_enabled=self.pool.routed_gemv is not None,
                decode_batches=self.pool.routed_decode_batches,
                gemv_calls=(
                    0 if self.pool.routed_gemv is None else self.pool.routed_gemv.calls
                ),
                projections=(
                    0 if self.pool.routed_wmma is None else self.pool.routed_wmma.calls
                ),
            ),
            indexers=[scorer.stats() for scorer in self.query_indexers],
            suffix_prefill=(
                None if self.suffix_prefill is None else self.suffix_prefill.stats()
            ),
            attention=(
                None if self.fused_attention is None else self.fused_attention.stats()
            ),
            selected_kv=(
                None
                if self.gathered_attention is None
                else self.gathered_attention.stats()
            ),
        )

    def set_native_linear_kernel(self, name):
        with self._call_lock:
            self._check_context()
            if self._contexts.saved:
                raise RuntimeError("finish request checkpoints before changing kernels")
            if (
                self.position
                or self._failed
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError("reset every context before changing native kernels")
            if self.compiled_math_enabled:
                raise RuntimeError(
                    "disable compiled regions before changing native kernels"
                )
            torch.cuda.current_stream(self.device).synchronize()
            self.pool.set_native_linear_kernel(name)
            self.checkpoint.set_native_linear_kernel(name)
            self.native_linear_kernel = name

    def enable_native_promotions(
        self, *, quality_estimator=None, min_residence_seconds=0
    ):
        """Startup/reset boundary: attach upward-only policy to the sidecar pool."""
        with self._call_lock:
            self._check_context()
            if self.native_promotions is not None:
                raise RuntimeError("native promotions already enabled")
            if (
                self.compiled_math_enabled
                or self._contexts.saved
                or self.position
                or self._failed
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError("reset all contexts before enabling promotions")
            if self.retention_policy is None or self.pool.sidecars is None:
                raise ValueError("native promotions require retention and sidecars")
            # Construct policy before mutating published controller references.
            transitions = self.precision_transitions
            created = transitions is None
            if created:
                transitions = VersionTransitions(self.pool, self.precision_manifest)
            try:
                policy = NativePromotions(
                    self.retention_policy,
                    self.precision_manifest,
                    transitions,
                    quality_estimator=quality_estimator,
                    min_residence_seconds=min_residence_seconds,
                )
            except BaseException:
                if created:
                    transitions.close()
                raise
            self.precision_transitions = transitions
            self.native_promotions = policy

    def enable_local_refinements(self, *, limits):
        """Opt-in local-error-gated replacement of already compact versions."""
        from ds41_refinement import LocalRefinements

        with self._call_lock:
            self._check_context()
            if self.local_refinements is not None:
                raise RuntimeError("local refinements already enabled")
            if (
                self.compiled_math_enabled
                or self._contexts.saved
                or self.position
                or self._failed
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError("reset all contexts before enabling refinements")
            if self.pool.sidecars is None:
                raise ValueError("local refinements require sidecars")
            transitions = self.precision_transitions
            created = transitions is None
            if created:
                transitions = VersionTransitions(self.pool, self.precision_manifest)
            try:
                policy = LocalRefinements(
                    self.precision_manifest,
                    transitions,
                    source_identity=self.checkpoint.metadata["source_identity"],
                    limits=limits,
                )
            except BaseException:
                if created:
                    transitions.close()
                raise
            self.precision_transitions = transitions
            self.local_refinements = policy

    def enable_local_initial_tiers(self, *, limits, min_residence_seconds=60):
        """Opt-in initial compact assignment using fresh local expert evidence."""
        from ds41_initial_tiers import LocalInitialTiers

        with self._call_lock:
            self._check_context()
            if self.local_initial_tiers is not None:
                raise RuntimeError("local initial tiers already enabled")
            if (
                self.compiled_math_enabled
                or self._contexts.saved
                or self.position
                or self._failed
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError("reset all contexts before enabling initial tiers")
            if self.pool.sidecars is None or self.retention_policy is None:
                raise ValueError("local initial tiers require sidecars and retention")
            transitions = self.precision_transitions
            created = transitions is None
            if created:
                transitions = VersionTransitions(self.pool, self.precision_manifest)
            try:
                policy = LocalInitialTiers(
                    self.precision_manifest,
                    transitions,
                    source_identity=self.checkpoint.metadata["source_identity"],
                    limits=limits,
                    retention=self.retention_policy,
                    size_estimator=lambda target: (
                        self.pool._bytes(target.key),
                        self.pool._compact_bytes(target)[0],
                    ),
                    capacity_estimator=lambda: min(
                        15360, self.pool.budget // self.pool._bytes(("main", 0, 0))
                    ),
                    min_residence_seconds=min_residence_seconds,
                )
            except BaseException:
                if created:
                    transitions.close()
                raise
            self.precision_transitions = transitions
            self.local_initial_tiers = policy
            if self.native_promotions is not None:
                self.native_promotions.min_residence = max(
                    self.native_promotions.min_residence, policy.min_residence
                )

    def set_grouped_decode_budget(self, budget, *, mode="autotune", dense=False):
        """Attach a derived compute cache only at a clean request boundary."""
        budget = operator.index(budget)
        if type(dense) is not bool or (dense and (not budget or mode != "autotune")):
            raise ValueError("dense decode requires a grouped cache with autotuning")
        if not 0 <= budget <= 16 << 30 or mode not in ("autotune", "bmm", "compiled"):
            raise ValueError(
                "bounded grouped decode budget and supported mode required"
            )
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset all contexts and finish checkpoints before changing grouped decode"
                )
            if self.compiled_math_enabled:
                raise RuntimeError("grouped decode requires separate host control")
            torch.cuda.current_stream(self.device).synchronize()
            previous = self.grouped_decode
            replacement = previous
            if not budget:
                replacement = None
            elif previous is None or previous.mode != mode:
                from ds41_grouped_decode import GroupedDecode

                replacement = GroupedDecode(budget, ops=self.pool.ops, mode=mode)
            else:
                previous.set_budget(budget, reclaim=True)
            dense_targets = (
                {
                    id(child)
                    for name, child in self.model.named_modules()
                    if name.rsplit(".", 1)[-1] in ("wq_a", "wq_b", "wo_b")
                    and "indexer" not in name.split(".")
                    and isinstance(child, NativeLinear)
                    and child.bits == 8
                }
                if dense
                else set()
            )
            for child in self.model.modules():
                if isinstance(child, GroupedOutputProjection):
                    child.decode_executor = replacement
                elif isinstance(child, NativeLinear):
                    child.decode_executor = (
                        replacement if id(child) in dense_targets else None
                    )
            self.grouped_decode = replacement
            self.pool.ops.grouped_decode_identity = (
                None
                if replacement is None
                else dict(
                    mode=mode,
                    derived_weight_dtype="BF16_lossless",
                    activation="native_FP8_QAT",
                    experimental=True,
                    dense_projections=["wq_a", "wq_b", "wo_b"] if dense else [],
                    dense_scope="main_and_draft_attention" if dense else None,
                )
            )
            if previous is not None and previous is not replacement:
                previous.close()

    def set_dense_vendor_budget(self, budget):
        """Change the derived dense cache only at a clean request boundary."""
        budget = operator.index(budget)
        if budget < 0:
            raise ValueError("negative vendor dense budget")
        with self._call_lock:
            self._check_context()
            if (
                budget
                and not self.deterministic_math
                and not self.dense_vendor_grouped
                and not self.bulk_prefill_gemm
            ):
                raise RuntimeError("vendor cache requires deterministic_math=True")
            if budget and self.mtp_enabled and not self.dense_vendor_prefill_only:
                raise RuntimeError(
                    "vendor dense GEMM is not qualified for speculative verification"
                )
            if self._contexts.saved or any(
                c.position or c.failed for c in self._contexts.contexts.values()
            ):
                raise RuntimeError(
                    "reset all contexts and finish checkpoints before changing vendor execution"
                )
            if self.compiled_math_enabled:
                raise RuntimeError(
                    "disable compiled math before changing vendor execution"
                )
            torch.cuda.current_stream(self.device).synchronize()
            if self.dense_vendor is None:
                self.dense_vendor = DenseVendorCache(
                    budget,
                    active=False,
                    grouped=self.dense_vendor_grouped,
                    chunk_rows=self.dense_prefill_chunk_rows,
                    workspace_bytes=(512 if self.bulk_prefill_gemm else 128) << 20,
                )
            else:
                self.dense_vendor.set_budget(budget, reclaim=True)
            for child in self.model.modules():
                if isinstance(child, NativeLinear) and child.bits == 8:
                    child.vendor_cache = self.dense_vendor if budget else None

    def set_compressor_projection(self, enabled):
        """Opt-in fixed projection, retaining original compressor buffer owners."""
        if type(enabled) is not bool:
            raise ValueError("compressor projection selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(
                    c.position or c.failed or getattr(c, "draft_position", 0)
                    for c in self._contexts.contexts.values()
                )
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing compressor projection"
                )
            if self.compiled_math_enabled:
                raise RuntimeError(
                    "compressor projection requires separate host control"
                )
            from ds41_compressor import FixedCompressor

            previous = getattr(self, "compressor_projection", None)
            bindings = []
            for name, parent in self.model.named_modules():
                child = getattr(parent, "compressor", None)
                if isinstance(child, FixedCompressor):
                    if child.projection is not previous:
                        raise RuntimeError("compressor adapter is not runtime-owned")
                    bindings.append((name, parent, child.base))
                elif isinstance(child, self.helpers.Compressor):
                    bindings.append((name, parent, child))
            if not bindings:
                raise RuntimeError("no native compressors to configure")
            torch.cuda.current_stream(self.device).synchronize()
            replacement = None
            identity = None
            adapters = []
            if enabled:
                from ds41_f32_projection import FixedF32Projection

                replacement = FixedF32Projection(mode="bf16_triton")
                adapters = [
                    FixedCompressor(base, replacement) for _, _, base in bindings
                ]
                weights = [
                    getattr(base, field).weight
                    for _, _, base in bindings
                    for field in (
                        ("wkv",) if base.compress_ratio == 1 else ("wkv", "wgate")
                    )
                ]
                replacement.prepare(weights)
                identity = dict(
                    projection=json.loads(json.dumps(replacement.identity)),
                    adapter_sha256=hashlib.sha256(
                        Path(__file__).with_name("ds41_compressor.py").read_bytes()
                    ).hexdigest(),
                    bindings=[
                        dict(parent=name, ratio=base.compress_ratio)
                        for name, _, base in bindings
                    ],
                )
            for i, (_, parent, base) in enumerate(bindings):
                parent.compressor = adapters[i] if enabled else base
            self.compressor_projection = replacement
            self.pool.ops.compressor_projection_identity = identity

    def set_attention_score_reuse(self, enabled):
        """Opt-in prefill score reuse only at an empty owner context boundary."""
        if type(enabled) is not bool:
            raise ValueError("attention score reuse selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(
                    c.position or c.failed or getattr(c, "draft_position", 0)
                    for c in self._contexts.contexts.values()
                )
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing attention scores"
                )
            if self.compiled_math_enabled or self.fused_attention is None:
                raise RuntimeError(
                    "score reuse requires fused attention and separate host control"
                )
            torch.cuda.current_stream(self.device).synchronize()
            self.fused_attention.set_score_reuse(
                enabled, scale=self.model.layers[0].attn.base.softmax_scale
            )
            self.pool.ops.attention_score_reuse_identity = (
                self.fused_attention.identity.get("score_reuse")
            )

    def set_fused_index_scores(self, enabled):
        """Use the bounded fused score operator only at clean context boundaries."""
        if type(enabled) is not bool:
            raise ValueError("fused index scores selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing index scores"
                )
            if (
                self.compiled_math_enabled
                or not self.query_indexers
                or self.args.index_head_dim != 128
            ):
                raise RuntimeError(
                    "fused index scores require bounded 128-wide scoring and separate control"
                )
            torch.cuda.current_stream(self.device).synchronize()
            if enabled and self.index_score_backend is None:
                from ds41_indexer_score import FusedIndexerScore

                self.index_score_backend = FusedIndexerScore(ops=self.pool.ops)
            for scorer in self.query_indexers:
                scorer.score_backend = self.index_score_backend if enabled else None
            self.fused_index_scores = enabled

    def set_stable_index_ties(self, enabled):
        """Select unique score/index priorities only with empty request state."""
        if type(enabled) is not bool:
            raise ValueError("stable index tie selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing index ties"
                )
            if self.compiled_math_enabled or not self.query_indexers:
                raise RuntimeError(
                    "index tie selection requires bounded index scoring and separate control"
                )
            torch.cuda.current_stream(self.device).synchronize()
            if enabled and self.index_selector is None:
                from ds41_index_topk import StableIndexTopK

                self.index_selector = StableIndexTopK()
            for scorer in self.query_indexers:
                scorer.selector = self.index_selector if enabled else None
            self.stable_index_ties = enabled

    def set_native_hc_split(self, enabled):
        """Swap only split/Sinkhorn at an empty request-state boundary."""
        if type(enabled) is not bool:
            raise ValueError("native HC split selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing HC split"
                )
            if (
                self.compiled_math_enabled
                or not (self.ordered_hc_enabled or self.deterministic_math)
                or self.args.hc_mult != 4
            ):
                raise RuntimeError(
                    "native HC4 split requires ordered/deterministic HC and separate control"
                )
            torch.cuda.current_stream(self.device).synchronize()
            if enabled and self.hc_split is None:
                from ds41_hc_split import NativeHCSplit

                self.hc_split = NativeHCSplit(ops=self.pool.ops, decode_only=False)
            for block in list(self.model.layers) + list(self.model.mtp):
                block._native_hc_split = self.hc_split if enabled else None
            self.native_hc_split_enabled = enabled

    def set_fused_hc(self, enabled):
        """Select compiled pre/post at a clean boundary; keep HC mixes unchanged."""
        if type(enabled) is not bool:
            raise ValueError("fused HC selection must be boolean")
        with self._call_lock:
            self._check_context()
            if (
                self.position
                or self._failed
                or self._transactions
                or self._contexts.saved
                or any(c.position or c.failed for c in self._contexts.contexts.values())
            ):
                raise RuntimeError(
                    "reset contexts and finish checkpoints before changing fused HC"
                )
            if self.compiled_math_enabled:
                raise RuntimeError("disable compiled regions before changing fused HC")
            torch.cuda.current_stream(self.device).synchronize()
            if enabled and self.fused_hc is None:
                from ds41_hc_fused import FusedHC

                # Build completely before replacing either method.
                self.fused_hc = FusedHC()
            cls = self.helpers.Block
            if enabled:
                backend = self.fused_hc

                def pre(block, x, weights):
                    return backend.pre(x, weights)

                def post(block, x, residual, weights, comb):
                    return backend.post(x, residual, weights, comb)

                cls.hc_pre, cls.hc_post = pre, post
            else:
                cls.hc_pre = self._eager_math[(cls, "hc_pre")]
                cls.hc_post = self._eager_math[(cls, "hc_post")]
            self.fused_hc_enabled = enabled

    def set_compiled_math(self, enabled, *, regions=None):
        """Switch only at an idle reset boundary; no silent eager fallback."""
        with self._call_lock:
            self._check_context()
            if (
                getattr(
                    getattr(getattr(self, "pool", None), "ops", None),
                    "compressor_projection_identity",
                    None,
                )
                is not None
            ):
                raise RuntimeError(
                    "disable compressor projection before changing compiled regions"
                )
            if (
                getattr(
                    getattr(getattr(self, "pool", None), "ops", None),
                    "attention_score_reuse_identity",
                    None,
                )
                is not None
            ):
                raise RuntimeError(
                    "disable attention score reuse before changing compiled regions"
                )
            if getattr(self, "router_projection", None) is not None:
                raise RuntimeError(
                    "disable fixed router projection before changing compiled regions"
                )
            if getattr(self, "grouped_decode", None) is not None:
                raise RuntimeError(
                    "disable grouped decode before changing compiled regions"
                )
            if getattr(getattr(self, "pool", None), "routed_wmma", None) is not None:
                raise RuntimeError(
                    "disable grouped routed execution before changing compiled regions"
                )
            if getattr(self, "fused_hc_enabled", False):
                raise RuntimeError("disable fused HC before changing compiled regions")
            if getattr(self, "native_hc_split_enabled", False):
                raise RuntimeError(
                    "disable native HC split before changing compiled regions"
                )
            if getattr(self, "fused_index_scores", False):
                raise RuntimeError(
                    "disable fused index scores before changing compiled regions"
                )
            if getattr(self, "stable_index_ties", False):
                raise RuntimeError(
                    "disable stable index ties before changing compiled regions"
                )
            if (
                self.position
                or self._failed
                or (
                    self._contexts is not None
                    and any(
                        c.position or c.failed for c in self._contexts.contexts.values()
                    )
                )
            ):
                raise RuntimeError(
                    "reset every request context before changing target math execution"
                )
            torch.cuda.current_stream(self.device).synchronize()
            if self._contexts is not None and self._contexts.saved:
                raise RuntimeError(
                    "finish request checkpoints before changing compiled math"
                )
            if enabled and self.mtp_enabled:
                raise RuntimeError(
                    "native DSpark currently requires uncompiled reference math"
                )
            if enabled and self.ordered_hc_enabled:
                raise RuntimeError("ordered HC is not qualified with compiled regions")
            if enabled and self.deterministic_math:
                raise RuntimeError(
                    "deterministic control profile is not qualified with compiled math"
                )
            if enabled and self.dense_vendor is not None and self.dense_vendor.budget:
                raise RuntimeError(
                    "vendor dense cache is not qualified with compiled math"
                )
            if enabled and self.pool.transient_fp4 is not None:
                raise RuntimeError(
                    "expert vendor prefill is not qualified with compiled math"
                )
            if enabled and self.native_linear_kernel != "reference":
                raise RuntimeError(
                    "compiled regions currently require reference native kernels"
                )
            if enabled and self._compiled_math is None:
                from ds41_compiled import CompiledMath

                self._compiled_math = CompiledMath()
            math = self._compiled_math
            regions = (
                set(("expert", "rms") if regions is None else regions)
                if enabled
                else set()
            )
            if not regions <= set(("expert", "rms", "experimental_hc")):
                raise ValueError("invalid compiled region")
            self.pool.set_compiled_executor(
                math.expert if "expert" in regions else None
            )
            for (cls, name), function in self._eager_math.items():
                setattr(cls, name, function)
            if regions:

                def norm_forward(norm, x):
                    return math.rms_norm(x, norm.weight, norm.eps)

                def expert_forward(expert, x, weights=None):
                    return math.expert(
                        x,
                        1.0 if weights is None else weights,
                        expert.w1.weight,
                        expert.w1.scale,
                        expert.w3.weight,
                        expert.w3.scale,
                        expert.w2.weight,
                        expert.w2.scale,
                        expert.swiglu_limit,
                        expert.w1.bits,
                    )

                def mixes(block, x, fn, scale, base):
                    return math.hc_mixes(
                        x,
                        fn,
                        scale,
                        base,
                        block.norm_eps,
                        block.hc_mult,
                        block.hc_sinkhorn_iters,
                        block.hc_eps,
                    )

                def pre(block, x, weights):
                    return math.hc_pre(x, weights)

                def post(block, x, residual, weights, comb):
                    return math.hc_post(x, residual, weights, comb)

                if "rms" in regions:
                    self.helpers.RMSNorm.forward = norm_forward
                if "expert" in regions:
                    self.helpers.Expert.forward = expert_forward
                if "experimental_hc" in regions:
                    self.helpers.Block.hc_mixes = mixes
                    self.helpers.Block.hc_pre = pre
                    self.helpers.Block.hc_post = post
            self.compiled_math_enabled = bool(regions)
            self.compiled_regions = tuple(sorted(regions))

    @torch.inference_mode()
    def create_context(self):
        """Admit independent request KV/history, sharing dense/expert weights."""
        with self._call_lock:
            self._check_context()
            return self._contexts.create()

    @torch.inference_mode()
    def activate_context(self, key):
        with self._call_lock:
            self._check_context()
            # Validate before altering current metadata or module bindings.
            if key not in self._contexts.contexts:
                raise KeyError(key)
            previous = self._contexts.contexts[self._contexts.active]
            previous.position, previous.failed = self.position, self._failed
            previous.last_precision_epoch = self.last_precision_epoch
            context = self._contexts.activate(key)
            self.position, self._failed = context.position, context.failed
            self.last_precision_epoch = context.last_precision_epoch
            self.helpers.shared_attn = self.helpers.SharedAttentionRuntime()

    def _poll_precision(self):
        if self.precision_transitions is None:
            return []
        results = self.precision_transitions.poll()
        if self.retention_policy is not None and any(
            result["status"] == "published" for result in results
        ):
            # Remap soft hints before any new forward can evict a newly loaded
            # native version while retaining its obsolete compact identity.
            self._publish_retention()
        return results

    def _refresh_retention(self):
        if self.retention_policy is None:
            return
        self.retention_policy.observe(
            self.route_journal.accepted_after(self.retention_policy.last_ordinal)
        )
        self._publish_retention()
        if self.native_promotions is not None:
            self.native_promotions.tick(
                capacity=self.pool.budget // self.pool._bytes(("main", 0, 0))
            )
        if self.local_initial_tiers is not None:
            self.local_initial_tiers.tick()

    def poll_idle_precision(self):
        """Owner idle maintenance only, with no request or verification views."""
        with self._call_lock:
            self._check_context()
            if (
                self._transactions
                or self._contexts.saved
                or len(self._contexts.contexts) != 1
            ):
                return []
            return self._poll_precision()

    def _publish_retention(self):
        # Native payload capacity is conservative for smaller compact versions.
        capacity = self.pool.budget // self.pool._bytes(("main", 0, 0))
        snapshot = self.precision_manifest.snapshot()
        self.pool.set_preferred_versions(
            snapshot.version(v.key) for v in self.retention_policy.preferred(capacity)
        )

    def _release_retention(self, key):
        if self.retention_policy is not None:
            request = self._contexts.contexts[key].request_id
            digest = hashlib.blake2b(request.encode(), digest_size=16).hexdigest()
            self.retention_policy.release(digest)
            # Do not replay old journal rows after removing request ownership.
            self._publish_retention()

    def release_context(self, key):
        with self._call_lock:
            self._check_context()
            # Validate release constraints before changing policy ownership.
            if key == 0:
                raise ValueError("default context cannot be released")
            if key == self._contexts.active:
                raise RuntimeError("activate another context before release")
            self._release_retention(key)
            self._contexts.release(key)
            handle = self._transactions.pop(key, None)
            if self.sample_transactions is not None and handle is not None:
                self.sample_transactions.abort(handle)
            if self.route_journal is not None and handle is not None:
                self.route_journal.abort(handle)

    @torch.inference_mode()
    def reset(self):
        with self._call_lock:
            self._check_context()
            with torch.cuda.device(self.device), torch.device(f"cuda:{self.device}"):
                self._release_retention(self._contexts.active)
                self._contexts.reset()
                handle = self._transactions.pop(self._contexts.active, None)
                if self.sample_transactions is not None and handle is not None:
                    self.sample_transactions.abort(handle)
                if self.route_journal is not None and handle is not None:
                    self.route_journal.abort(handle)
                self.helpers.shared_attn = self.helpers.SharedAttentionRuntime()
            self.position = 0
            self._failed = False
            self.last_precision_epoch = None

    @torch.inference_mode()
    def seed_draft(self, main_hidden, start_pos=0, *, initial_tail=False):
        """Append target features, or explicitly seed a complete initial tail.

        Suffix prefill returns only the last window of MTP features. Its initial
        tail may skip discarded prefix rows only when no draft state exists.
        Subsequent seeds retain the strict contiguous-append contract.
        """
        with self._call_lock:
            self._check_context()
            if not self.mtp_enabled:
                raise RuntimeError("native DSpark is disabled")
            context = self._contexts.contexts[self._contexts.active]
            if self._failed:
                raise RuntimeError("reset/rollback the failed request")
            if type(initial_tail) is not bool:
                raise ValueError("initial_tail must be boolean")
            if initial_tail:
                if (
                    start_pos != 0
                    or context.draft_position != 0
                    or main_hidden.ndim != 3
                    or main_hidden.shape[1] != min(self.position, self.args.window_size)
                ):
                    raise ValueError(
                        "initial draft tail must cover the complete window"
                    )
                start_pos = self.position - main_hidden.shape[1]
            if (
                main_hidden.ndim != 3
                or main_hidden.shape[0] != 1
                or main_hidden.shape[2]
                != self.args.dim * len(self.args.dspark_target_layer_ids)
                or main_hidden.dtype != torch.bfloat16
                or not main_hidden.shape[1]
                or (not initial_tail and start_pos != context.draft_position)
                or start_pos + main_hidden.shape[1] > self.position
            ):
                raise ValueError(
                    "draft seed must append accepted contiguous target features"
                )
            try:
                main_x = self.model.mtp[0].main_norm(
                    self.model.mtp[0].main_proj(main_hidden)
                )
                for layer in self.model.mtp:
                    layer.attn.seed(main_x, start_pos)
            except BaseException:
                self._failed = context.failed = True
                raise
            context.draft_position = start_pos + main_hidden.shape[1]

    @torch.inference_mode()
    def draft(self, input_ids, last_main_hidden):
        """Produce the trained five-position draft, without advancing target KV."""
        with self._call_lock:
            self._check_context()
            if not self.mtp_enabled:
                raise RuntimeError("native DSpark is disabled")
            context = self._contexts.contexts[self._contexts.active]
            if self._failed:
                raise RuntimeError("reset/rollback the failed request")
            start_pos = self.position - 1
            if start_pos < 1 or context.draft_position != self.position:
                raise ValueError(
                    "seed draft KV through the current target position first"
                )
            if self.position + self.args.dspark_block_size > self.args.max_seq_len:
                raise ValueError("insufficient context for the trained draft block")
            if (
                last_main_hidden.shape
                != (1, 1, self.args.dim * len(self.args.dspark_target_layer_ids))
                or last_main_hidden.dtype != torch.bfloat16
            ):
                raise ValueError("one last native target feature row required")
            if input_ids.shape not in ((1,), (1, 1)) or input_ids.dtype != torch.int64:
                raise ValueError("one known next token required")
            try:
                with vendor_math() if self.deterministic_math else nullcontext():
                    return self.model.forward_spec(
                        input_ids.reshape(1), last_main_hidden, start_pos
                    )
            except BaseException:
                self._failed = context.failed = True
                raise

    @torch.inference_mode()
    def begin_transaction(self):
        with self._call_lock:
            self._check_context()
            key = self._contexts.active
            if self._failed:
                raise RuntimeError("cannot checkpoint a failed request")
            if key in self._transactions:
                raise RuntimeError("request transaction already open")
            if self.precision_transitions is not None:
                self._poll_precision()
            context = self._contexts.contexts[key]
            context.position, context.failed = self.position, self._failed
            context.last_precision_epoch = self.last_precision_epoch
            handle = self._contexts.save(self.precision_manifest.snapshot())
            if self.route_journal is not None:
                try:
                    self.route_journal.begin(handle)
                except BaseException:
                    self._contexts.discard(handle)
                    raise
            if self.sample_transactions is not None:
                self.sample_transactions.begin(handle, context.request_id)
            self._transactions[key] = handle
            return handle

    @torch.inference_mode()
    def rollback_transaction(self, handle):
        with self._call_lock:
            self._check_context()
            if self._transactions.get(self._contexts.active) != handle:
                raise ValueError("transaction is not active for this request")
            try:
                self._contexts.restore(handle)
                self.helpers.shared_attn = self.helpers.SharedAttentionRuntime()
            except BaseException:
                self._failed = True
                self._contexts.contexts[self._contexts.active].failed = True
                raise
            context = self._contexts.contexts[self._contexts.active]
            self.position, self._failed = context.position, context.failed
            self.last_precision_epoch = context.last_precision_epoch
            if self.route_journal is not None:
                self.route_journal.rollback(handle)
            if self.sample_transactions is not None:
                self.sample_transactions.rollback(handle)

    def commit_transaction(self, handle):
        with self._call_lock:
            self._check_context()
            if self._transactions.get(self._contexts.active) != handle:
                raise ValueError("transaction is not active for this request")
            if self._failed:
                raise RuntimeError("rollback failed work before committing")
            if self.route_journal is not None:
                torch.cuda.current_stream(self.device).synchronize()
                self.route_journal.commit(handle)
                self._refresh_retention()
            if self.sample_transactions is not None:
                if self.route_journal is None:
                    torch.cuda.current_stream(self.device).synchronize()
                self.sample_transactions.commit(handle)
            self._contexts.discard(handle)
            del self._transactions[self._contexts.active]

    @torch.inference_mode()
    def forward(
        self,
        ids,
        start_pos=0,
        *,
        precision_snapshot=None,
        transaction=None,
        full_logits=False,
    ):
        """Return token, logits and right-aligned native MTP target features.

        Experimental suffix prefill returns only the final window of features;
        seed that initial window with ``seed_draft(..., initial_tail=True)``.
        Ordinary and verification calls retain all their input feature rows.
        """
        with self._call_lock:
            self._check_context()
            if self._failed:
                raise RuntimeError("reset the failed target context before reuse")
            if (
                ids.ndim != 2
                or ids.shape[0] != 1
                or not ids.shape[1]
                or start_pos != self.position
                or start_pos + ids.shape[1] > self.args.max_seq_len
            ):
                raise ValueError(
                    "target request exceeds context/batch or has a discontinuous position"
                )
            if type(full_logits) is not bool:
                raise ValueError("full_logits must be boolean")
            if start_pos and ids.shape[1] > 5:
                raise ValueError(
                    "target verification chunks are limited to five positions"
                )
            if start_pos and ids.shape[1] > 1 and self.compiled_math_enabled:
                raise ValueError("compiled target chunks are not qualified")
            if precision_snapshot is not None and not isinstance(
                precision_snapshot, PrecisionSnapshot
            ):
                raise ValueError("immutable PrecisionSnapshot required")
            active_transaction = self._transactions.get(self._contexts.active)
            if transaction is not None and transaction != active_transaction:
                raise ValueError("transaction is not active for this request")
            if active_transaction is not None:
                if precision_snapshot is not None:
                    raise ValueError("an open transaction owns its precision snapshot")
                snapshot = self._contexts._valid_saved(active_transaction).precision
            else:
                if (
                    precision_snapshot is None
                    and self.precision_transitions is not None
                ):
                    self._poll_precision()
                snapshot = precision_snapshot or self.precision_manifest.snapshot()
            self._expert_view.snapshot = snapshot
            self._expert_view.observer = None
            self._expert_view.request_id = self._contexts.contexts[
                self._contexts.active
            ].request_id
            self._expert_view.start_position = start_pos
            trace_handle = (
                active_transaction if active_transaction is not None else object()
            )
            trace_started = False
            sample_started = False
            try:
                if self.sample_transactions is not None:
                    if active_transaction is None:
                        self.sample_transactions.begin(
                            trace_handle, self._expert_view.request_id
                        )
                        sample_started = True
                    if not self.sample_bank.paused:
                        self._expert_view.observer = self.sample_transactions.observer(
                            trace_handle
                        )
                if self.route_journal is not None:
                    if active_transaction is None:
                        self.route_journal.begin(trace_handle)
                    trace_started = True
                    self._expert_view.routes = self.route_journal
                    self._expert_view.route_transaction = trace_handle
                with (
                    torch.cuda.device(self.device),
                    torch.device(f"cuda:{self.device}"),
                    vendor_math() if self.deterministic_math else nullcontext(),
                    (
                        self.pool.transient_fp4.scope(start_pos == 0)
                        if self.pool.transient_fp4 is not None
                        else nullcontext()
                    ),
                    (
                        self.dense_vendor.scope(
                            start_pos == 0 or not self.dense_vendor_prefill_only
                        )
                        if self.dense_vendor is not None
                        else nullcontext()
                    ),
                    (
                        self.engram_prefetch.scope(start_pos, ids.shape[1])
                        if getattr(self, "engram_prefetch", None) is not None
                        else nullcontext()
                    ),
                ):
                    self.model.head.all_positions = full_logits
                    if start_pos and ids.shape[1] > 1:
                        with attention_chunk(self.helpers, ids.shape[1]):
                            result = self.model(
                                ids.to(f"cuda:{self.device}"), start_pos
                            )
                    else:
                        result = self.model(ids.to(f"cuda:{self.device}"), start_pos)
                if active_transaction is None:
                    if self.route_journal is not None or sample_started:
                        torch.cuda.current_stream(self.device).synchronize()
                    if self.route_journal is not None:
                        self.route_journal.commit(trace_handle)
                        trace_started = False
                        self._refresh_retention()
                    if sample_started:
                        self.sample_transactions.commit(trace_handle)
                        sample_started = False
            except BaseException:
                if trace_started:
                    if active_transaction is None:
                        self.route_journal.abort(trace_handle)
                    else:
                        self.route_journal.rollback(trace_handle)
                if sample_started:
                    self.sample_transactions.abort(trace_handle)
                elif (
                    self.sample_transactions is not None
                    and active_transaction is not None
                ):
                    self.sample_transactions.rollback(active_transaction)
                self._failed = True
                self._contexts.contexts[self._contexts.active].failed = True
                raise
            finally:
                self._expert_view.routes = None
                self._expert_view.route_transaction = None
                self.model.head.all_positions = False
                self._expert_view.snapshot = None
                self._expert_view.observer = None
                self._expert_view.request_id = None
            self.last_precision_epoch = snapshot.epoch
            self.position += ids.shape[1]
            context = self._contexts.contexts[self._contexts.active]
            context.position, context.failed = self.position, self._failed
            context.last_precision_epoch = self.last_precision_epoch
            return result

    def close(self):
        with self._call_lock:
            if self._closed:
                return
            self._closed = True
            if self.engram_prefetch is not None:
                self.engram_prefetch.close()
                self.engram_prefetch = None
            for disk in self.disk_embeddings:
                disk.close()
            if self.precision_transitions is not None:
                self.precision_transitions.close()
                self.precision_transitions = None
            for lease in self._mtp_pins:
                lease.close()
            self._mtp_pins.clear()
            if self.mtp_pool is not None:
                self.mtp_pool.close()
                self.mtp_pool = None
            if self.pool is not None:
                self.pool.close()
            with torch.cuda.device(self.device):
                torch.cuda.current_stream().synchronize()
                if self.dense_vendor is not None:
                    self.dense_vendor.close()
                    self.dense_vendor = None
                if self.grouped_decode is not None:
                    self.grouped_decode.close()
                    self.grouped_decode = None
                self.model = None
                self._expert_view = None
                if self.route_journal is not None:
                    for handle in self._transactions.values():
                        self.route_journal.abort(handle)
                self._transactions.clear()
                if self.sample_transactions is not None:
                    self.sample_transactions.close()
                if self.retention_policy is not None:
                    self.retention_policy.requests.clear()
                self._state = []
                if self._contexts is not None:
                    self._contexts.close()
                    self._contexts = None
                self.pool = None
                if hasattr(self, "helpers"):
                    self.helpers.shared_attn = self.helpers.SharedAttentionRuntime()
                    self.helpers.precompute_freqs_cis.cache_clear()
                    self.helpers.get_window_topk_idxs.cache_clear()
                torch.cuda.empty_cache()
            self.checkpoint.close()
