"""Manual foreground text API; no daemon or automatic startup."""

import argparse
import fcntl
import math
from pathlib import Path
import sqlite3
from urllib.parse import quote
import uvicorn
from ds41_codec import TextCodec
from ds41_http import create_app
from ds41_scheduler import Scheduler
from ds41_serving_backend import TargetBackend
from ds41_samples import SampleBank
from ds41_routes import RouteJournal
from ds41_retention import RequestRetention


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=root / "cache/official-1017.sqlite")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8041)
    p.add_argument("--max-context", type=int, default=2048)
    p.add_argument("--expert-gib", type=int, default=32)
    p.add_argument("--engram-prefetch-mib", type=int, default=0)
    p.add_argument("--expert-io-workers", type=int, default=4)
    p.add_argument("--expert-prefetch", type=int, default=8)
    p.add_argument(
        "--router-projection",
        choices=("f32", "bf16_triton"),
        help="experimental fixed128row router projection; requires stable routing",
    )
    p.add_argument("--context-mib", type=int, default=256)
    p.add_argument("--max-active", type=int, default=4)
    p.add_argument("--queue-capacity", type=int, default=16)
    p.add_argument(
        "--owner-stack-seconds",
        type=int,
        default=0,
        help="diagnostic owner Python stack interval 1..600; zero disables",
    )
    p.add_argument("--compiled-math", action="store_true")
    p.add_argument(
        "--grouped-decode-cache-mib",
        type=int,
        default=0,
        help="experimental lossless BF16 cache for grouped output decode",
    )
    p.add_argument(
        "--grouped-decode-mode",
        choices=("autotune", "bmm", "compiled"),
        default="autotune",
    )
    p.add_argument(
        "--dense-decode",
        action="store_true",
        help="share grouped decode cache with autotuned wq_a/wq_b/wo_b projections",
    )
    p.add_argument(
        "--routed-wmma",
        action="store_true",
        help="experimental grouped main expert prefill and fused decode",
    )
    p.add_argument(
        "--routed-small-batches",
        action="store_true",
        help="experimental grouped expert verification batches below32rows",
    )
    p.add_argument(
        "--routed-small-gemv",
        action="store_true",
        help="experimental uniform GEMV verification through16positions",
    )
    p.add_argument(
        "--routed-fp4-decode",
        choices=("scalar", "pair"),
        default="scalar",
        help="packed FP4 decoder for routed WMMA prefill",
    )
    p.add_argument("--routed-chunk-rows", type=int, default=8192)
    p.add_argument(
        "--routed-stream-groups",
        type=int,
        default=0,
        help="opt-in cold native expert prefill overlap;0disables,1..32experts/group",
    )
    p.add_argument("--routed-decode", choices=("gemv", "wmma"), default="gemv")
    p.add_argument(
        "--fused-index-scores",
        action="store_true",
        help="experimental fused BF16 index scoring",
    )
    p.add_argument(
        "--native-hc-split",
        action="store_true",
        help="experimental Gufo HC4 split with Torch reduction order",
    )
    p.add_argument(
        "--stable-index-ties",
        action="store_true",
        help="experimental deterministic score/index priorities; requires bounded index scoring",
    )
    p.add_argument(
        "--fused-hc",
        action="store_true",
        help="experimental compiled HC pre/post; standalone memory/numerical qualification pending",
    )
    p.add_argument(
        "--suffix-prefill",
        action="store_true",
        help="experimental cold-text dependency-cone prefill; requires indexer workspace, MTP disabled",
    )
    p.add_argument(
        "--batched-engram",
        action="store_true",
        help="bounded native Engram row batches for long prefills",
    )
    p.add_argument(
        "--compressor-projection",
        choices=("bf16_triton",),
        help="experimental fixed BF16-origin/F32-output compressor math",
    )
    p.add_argument(
        "--attention-score-reuse",
        action="store_true",
        help="experimental qualified prefill geometry; requires fused sparse attention",
    )
    p.add_argument(
        "--fused-sparse-attention",
        action="store_true",
        help="experimental compiled TileLang sparse attention for gfx1151; eager host control",
    )
    p.add_argument(
        "--selected-kv",
        action="store_true",
        help="gather selected KV rows instead of copying the full prefix during decode",
    )
    p.add_argument(
        "--batched-chunk-index",
        action="store_true",
        help="batch causal ratio1 index work for2..16token verification chunks",
    )
    p.add_argument(
        "--ordered-hc",
        action="store_true",
        help="experimental ordered source-F32 HC projection",
    )
    p.add_argument(
        "--mtp",
        action="store_true",
        help="experimental native greedy speculation; reserves resident draft weights",
    )
    p.add_argument(
        "--stable-routing",
        action="store_true",
        help="experimental deterministic router tie selection with source projection/math",
    )
    p.add_argument(
        "--native-linear-kernel",
        choices=(
            "reference",
            "fp8_tiled",
            "fp4_integer",
            "fp4_integer_fp8_tiled",
            "fp4_integer_fp8_vector",
        ),
        default="reference",
    )
    p.add_argument(
        "--expert-prefill-gemm",
        action="store_true",
        help="experimental grouped FP4 expert prefill; decode stays native",
    )
    p.add_argument(
        "--dense-prefill-gemm",
        action="store_true",
        help="experimental grouped FP8 prefill; requires stable routing",
    )
    p.add_argument(
        "--bulk-prefill-gemm",
        action="store_true",
        help="experimental full BF16 GEMMs for dense/experts; changes accumulation order; requires stable routing",
    )
    p.add_argument(
        "--dense-prefill-chunk-rows",
        type=int,
        default=128,
        help="bulk dense GEMM query batch size, up to8192; scratch separately capped",
    )
    p.add_argument(
        "--indexer-workspace-mib",
        type=int,
        default=0,
        help="opt-in bounded initial-prefill score tiling,16..4096 MiB; zero disables",
    )
    p.add_argument("--dense-prefill-cache-mib", type=int, default=1024)
    p.add_argument("--expert-prefill-workspace-mib", type=int, default=128)
    p.add_argument(
        "--retain-experts",
        action="store_true",
        help="experimental request-local soft expert retention",
    )
    p.add_argument(
        "--idle-quantization-dir",
        type=Path,
        help="opt-in idle quantization/calibration; no automatic lower-tier publication",
    )
    p.add_argument("--sample-mib", type=int, default=0)
    p.add_argument(
        "--publish-local-refinements",
        action="store_true",
        help="experimental same-codec compact replacement after local held-out improvement; no native downgrades",
    )
    p.add_argument("--sample-every", type=int, default=1024)
    p.add_argument(
        "--assign-local-initial-tiers",
        action="store_true",
        help="experimental initial compact assignments passing local error gates; requires retention and idle calibration",
    )
    p.add_argument("--tier-min-residence-seconds", type=float, default=60)
    p.add_argument(
        "--sample-focus",
        action="store_true",
        help="focus accepted capture on one calibration expert per layer",
    )
    a = p.parse_args()
    if not 0 <= a.engram_prefetch_mib <= 1024 or (
        a.engram_prefetch_mib and not a.batched_engram
    ):
        p.error("Engram prefetch requires batched Engram and0..1024MiB")
    if not (1 <= a.expert_io_workers <= 32 and 1 <= a.expert_prefetch <= 32):
        p.error("expert IO workers and prefetch limit must be1..32")
    if a.dense_decode and (
        not a.grouped_decode_cache_mib or a.grouped_decode_mode != "autotune"
    ):
        p.error("dense decode requires a grouped decode cache with autotuning")
    if not 0 <= a.grouped_decode_cache_mib <= 16384 or (
        a.grouped_decode_cache_mib and a.compiled_math
    ):
        p.error("grouped decode needs0..16384MiB and separate host control")
    if a.routed_fp4_decode != "scalar" and not a.routed_wmma:
        p.error("packed FP4 decoder requires routed WMMA")
    if a.router_projection and (a.compiled_math or not a.stable_routing):
        p.error(
            "fixed router projection requires stable routing and separate host control"
        )
    if not 0 <= a.routed_stream_groups <= 32 or (
        a.routed_stream_groups and not a.routed_wmma
    ):
        p.error("streamed expert groups require routed WMMA and0..32experts/group")
    if a.routed_small_gemv and not (
        a.routed_wmma and a.routed_small_batches and a.routed_decode == "gemv"
    ):
        p.error("small GEMV requires routed WMMA, small batches and GEMV decode")
    if a.routed_small_batches and not a.routed_wmma:
        p.error("small routed batches require routed WMMA")
    if a.routed_decode == "wmma" and not (a.routed_wmma and a.routed_small_batches):
        p.error("WMMA decode requires routed WMMA and small-batch admission")
    if (
        a.mtp
        and a.routed_wmma
        and a.routed_decode == "gemv"
        and not a.routed_small_gemv
    ):
        p.error(
            "routed batched MTP requires uniform WMMA or --routed-small-gemv, with --routed-small-batches"
        )
    if a.routed_wmma and (a.compiled_math or not 32 <= a.routed_chunk_rows <= 32768):
        p.error("routed WMMA requires separate control and32..32768chunk rows")
    if a.native_hc_split and (a.compiled_math or not a.ordered_hc):
        p.error("native HC split requires ordered HC and separate host control")
    if a.fused_hc and a.compiled_math:
        p.error("select fused HC separately from the compiled-math control profile")
    if a.fused_index_scores and (not a.indexer_workspace_mib or a.compiled_math):
        p.error("fused index scores require bounded scoring and separate control")
    if a.stable_index_ties and (not a.indexer_workspace_mib or a.compiled_math):
        p.error("stable index ties require indexer workspace and separate control math")
    if (
        min(a.max_context, a.expert_gib, a.context_mib, a.max_active, a.queue_capacity)
        < 1
    ):
        p.error("context, memory and queue limits must be positive")
    if a.sample_mib < 0 or a.sample_every < 1:
        p.error("sample memory must be nonnegative and sample interval positive")
    if a.sample_focus and not a.sample_mib:
        p.error("sample focus requires a positive --sample-mib")
    if a.dense_prefill_cache_mib < 1:
        p.error("dense prefill cache budget must be positive")
    if a.suffix_prefill and (not a.indexer_workspace_mib or a.compiled_math or a.mtp):
        p.error(
            "suffix prefill requires indexer workspace and uncompiled non-MTP execution"
        )
    if a.indexer_workspace_mib and (
        a.compiled_math or not 16 <= a.indexer_workspace_mib <= 4096
    ):
        p.error("indexer workspace requires16..4096MiB and uncompiled control")
    if not 1 <= a.dense_prefill_chunk_rows <= (8192 if a.bulk_prefill_gemm else 128):
        p.error("dense chunks above128 require bulk prefill; maximum8192")
    if a.compressor_projection and a.compiled_math:
        p.error("compressor projection requires separate host control")
    if a.attention_score_reuse and (not a.fused_sparse_attention or a.compiled_math):
        p.error(
            "attention score reuse requires fused sparse attention and separate control"
        )
    if a.fused_sparse_attention and a.compiled_math:
        p.error("fused sparse attention currently requires uncompiled host control")
    if a.selected_kv and not a.fused_sparse_attention:
        p.error("selected KV gathering requires fused sparse attention")
    if a.batched_chunk_index and (not a.stable_index_ties or not a.fused_index_scores):
        p.error("batched chunk indexing requires stable index ties and fused scores")
    if a.bulk_prefill_gemm and (
        not a.stable_routing
        or a.compiled_math
        or a.expert_prefill_gemm
        or a.dense_prefill_gemm
    ):
        p.error(
            "bulk prefill requires stable routing and uncompiled control; choose bulk or grouped GEMMs"
        )
    if a.dense_prefill_gemm and (not a.stable_routing or a.compiled_math):
        p.error("dense prefill GEMM requires stable routing and uncompiled execution")
    if a.expert_prefill_workspace_mib < 1:
        p.error("expert prefill workspace must be positive")
    if a.expert_prefill_gemm and a.compiled_math:
        p.error("expert prefill GEMM currently requires uncompiled native execution")
    if a.stable_routing and a.compiled_math:
        p.error("stable routing is not qualified with compiled math")
    if a.ordered_hc and (not a.stable_routing or a.compiled_math):
        p.error("ordered HC requires stable routing and uncompiled source control math")
    if a.mtp and a.compiled_math:
        p.error("MTP currently requires eager control math")
    if a.compiled_math and a.native_linear_kernel != "reference":
        p.error("compiled math currently requires reference native kernels")
    if a.idle_quantization_dir is not None and not a.sample_mib:
        p.error("idle quantization requires a positive --sample-mib")
    if a.publish_local_refinements and a.idle_quantization_dir is None:
        p.error("local refinement publication requires --idle-quantization-dir")
    if a.assign_local_initial_tiers and (
        a.idle_quantization_dir is None or not a.retain_experts
    ):
        p.error(
            "initial tier assignment requires --idle-quantization-dir and --retain-experts"
        )
    if (
        not math.isfinite(a.tier_min_residence_seconds)
        or a.tier_min_residence_seconds < 0
    ):
        p.error("tier residence interval must be finite and nonnegative")
    if a.compiled_math and (a.retain_experts or a.idle_quantization_dir is not None):
        p.error("retention/idle maintenance are not qualified with compiled math")
    if not 0 <= a.owner_stack_seconds <= 600:
        p.error("owner stack interval must be 0..600 seconds")
    # Shared with the lab: do not collide with profiling/benchmark jobs.
    with open("/home/llm-server/llm-lab/run/suite.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(
            f'file:{quote(str(a.catalog.resolve()),safe="/")}?mode=ro', uri=True
        ) as db:
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
        codec = TextCodec(metadata["source_root"], max_context=a.max_context)

        def factory():
            backend = TargetBackend(
                a.catalog,
                route_journal=(
                    RouteJournal(per_layer=256, max_pending=2560)
                    if a.retain_experts
                    else None
                ),
                retention_policy=(
                    RequestRetention(max_requests=a.max_active + 1)
                    if a.retain_experts
                    else None
                ),
                max_context=a.max_context,
                expert_budget=a.expert_gib << 30,
                expert_io_workers=a.expert_io_workers,
                expert_prefetch_limit=a.expert_prefetch,
                context_budget=a.context_mib << 20,
                compiled_math=a.compiled_math,
                fused_hc=a.fused_hc,
                grouped_decode_budget=a.grouped_decode_cache_mib << 20,
                grouped_decode_mode=a.grouped_decode_mode,
                dense_decode=a.dense_decode,
                native_hc_split=a.native_hc_split,
                stable_index_ties=a.stable_index_ties,
                fused_index_scores=a.fused_index_scores,
                speculation=a.mtp,
                stable_routing=a.stable_routing,
                ordered_hc=a.ordered_hc,
                dense_vendor_grouped=a.dense_prefill_gemm,
                bulk_prefill_gemm=a.bulk_prefill_gemm,
                fused_sparse_attention=a.fused_sparse_attention,
                selected_kv=a.selected_kv,
                batched_chunk_index=a.batched_chunk_index,
                batched_engram=a.batched_engram,
                indexer_workspace=a.indexer_workspace_mib << 20,
                suffix_prefill=a.suffix_prefill,
                dense_prefill_chunk_rows=a.dense_prefill_chunk_rows,
                dense_vendor_budget=(
                    (a.dense_prefill_cache_mib << 20)
                    if (a.dense_prefill_gemm or a.bulk_prefill_gemm)
                    else 0
                ),
                expert_vendor_workspace=(
                    (a.expert_prefill_workspace_mib << 20)
                    if (a.expert_prefill_gemm or a.bulk_prefill_gemm)
                    else 0
                ),
                expert_vendor_grouped=a.expert_prefill_gemm,
                native_linear_kernel=a.native_linear_kernel,
                sample_bank=(
                    None
                    if not a.sample_mib
                    else SampleBank(
                        budget_bytes=a.sample_mib << 20,
                        sample_every=a.sample_every,
                        calibration_focus=a.sample_focus,
                    )
                ),
            )
            try:
                if a.compressor_projection:
                    backend.runtime.set_compressor_projection(True)
                if a.attention_score_reuse:
                    backend.runtime.set_attention_score_reuse(True)
                if a.router_projection:
                    backend.runtime.set_router_projection(a.router_projection)
                if a.engram_prefetch_mib:
                    backend.runtime.set_engram_prefetch(a.engram_prefetch_mib << 20)
                if a.routed_wmma:
                    backend.runtime.enable_routed_wmma(
                        chunk_rows=a.routed_chunk_rows,
                        small_batches=a.routed_small_batches,
                        decode=a.routed_decode == "gemv",
                        small_gemv=a.routed_small_gemv,
                        fp4_decode=a.routed_fp4_decode,
                        stream_groups=a.routed_stream_groups,
                    )
                if a.idle_quantization_dir is not None:
                    backend.enable_idle_calibration(
                        a.idle_quantization_dir,
                        publish_refinements=a.publish_local_refinements,
                        assign_initial_tiers=a.assign_local_initial_tiers,
                        tier_min_residence=a.tier_min_residence_seconds,
                    )
                return backend
            except BaseException:
                backend.close()
                raise

        scheduler = Scheduler(
            factory, capacity=a.queue_capacity, max_active=a.max_active
        )
        sampler = None
        try:
            if a.owner_stack_seconds:
                from ds41_diagnostics import OwnerStackSampler

                sampler = OwnerStackSampler(
                    scheduler.thread, interval=a.owner_stack_seconds
                )
            app = create_app(scheduler, codec)
            # One process owns the model. ASGI handles HTTP concurrency only.
            uvicorn.run(app, host=a.host, port=a.port, workers=1, limit_concurrency=64)
        finally:
            if sampler is not None:
                sampler.close()
            scheduler.close()


if __name__ == "__main__":
    main()
