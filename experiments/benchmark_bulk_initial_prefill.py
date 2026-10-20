"""Bounded whole-target prefill pilot; no prefix reuse, native source weights.

Uses a token-counted prefix of the frozen64K source prompt. Direct inference,
not HTTP/template-equivalent acceptance. Experimental bulk/fused numerics.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import signal
import torch
from ds41_model import TargetRuntime
from ds41_deadline import InferenceDeadline

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=8192)
p.add_argument("--decode", type=int, default=16)
p.add_argument("--expert-gib", type=int, default=96)
p.add_argument("--engram-prefetch-mib", type=int, default=0)
p.add_argument("--expert-io-workers", type=int, default=4)
p.add_argument("--expert-prefetch", type=int, default=8)
p.add_argument("--router-projection", choices=("f32", "bf16_triton"))
p.add_argument("--indexer-workspace-mib", type=int, default=0)
p.add_argument("--stable-index-ties", action="store_true")
p.add_argument("--fused-index-scores", action="store_true")
p.add_argument("--smoke-index-score-compare", action="store_true")
p.add_argument("--dense-chunk-rows", type=int, default=128)
p.add_argument("--attention-prefill-chunk-rows", type=int, default=0)
p.add_argument("--smoke-attention-compare", action="store_true")
p.add_argument("--fused-hc", action="store_true")
p.add_argument("--native-hc-split", action="store_true")
p.add_argument("--smoke-hc-split-compare", action="store_true")
p.add_argument("--smoke-hc-compare", action="store_true")
p.add_argument("--routed-wmma", action="store_true")
p.add_argument("--routed-fp4-decode", choices=("scalar", "pair"), default="scalar")
p.add_argument("--prefill-op-timing", action="store_true")
p.add_argument("--profile-prefill-layers", nargs="*", type=int, default=[])
p.add_argument("--attention-projection-timing", action="store_true")
p.add_argument("--attention-score-reuse", action="store_true")
p.add_argument("--compressor-projection", choices=("bf16_triton",))
p.add_argument(
    "--attention-replay-probe",
    action="store_true",
    help="diagnostic real last-tile A/B; requires 64K and stopping after at least3 layers",
)
p.add_argument(
    "--compiled-fp4-indexer",
    action="store_true",
    help="experimental compiled existing indexer QAT equations; prepare outside timing",
)
p.add_argument(
    "--stop-after-layers",
    type=int,
    default=0,
    help="diagnostic only: stop after 1..40 layers, no model TPS or decode",
)
p.add_argument("--inference-seconds", type=int, default=600)
p.add_argument("--routed-small-batches", action="store_true")
p.add_argument(
    "--profile-decode",
    action="store_true",
    help="capture one extra decode after timed samples; profiler time is not TPS",
)
p.add_argument("--routed-chunk-rows", type=int, default=8192)
p.add_argument("--routed-stream-groups", type=int, default=0)
p.add_argument("--suffix-prefill", action="store_true")
p.add_argument("--smoke-tokens", type=int, default=0)
p.add_argument("--report", type=Path)
p.add_argument("--experimental-external-base", type=Path)
p.add_argument("--external-store", type=Path, default=Path("cache/external-base"))
p.add_argument("--warm-fixed-base", action="store_true")
p.add_argument(
    "--decode-lru",
    action="store_true",
    help="drop fixed warm eviction preferences after prefill",
)
p.add_argument(
    "--release-prefill-workspace",
    action="store_true",
    help="release unused Torch allocator blocks before timed decode",
)
p.add_argument("--reverify-source", action="store_true")
a = p.parse_args()
if any(not 0 <= layer < 40 for layer in a.profile_prefill_layers) or (
    a.profile_prefill_layers and (a.stop_after_layers or a.suffix_prefill)
):
    p.error("prefill profiles require full ordinary prefill and layer IDs0..39")
if not 0 <= a.stop_after_layers <= 40 or (a.stop_after_layers and a.suffix_prefill):
    p.error("layer stop requires 1..40 ordinary layers, without suffix prefill")
if a.attention_projection_timing and not a.prefill_op_timing:
    p.error("projection timing requires prefill operator timing")
if a.attention_replay_probe and a.attention_score_reuse:
    p.error("choose score reuse or baseline replay probe")
if a.attention_replay_probe and (
    a.tokens != 65536
    or a.stop_after_layers < 3
    or a.attention_prefill_chunk_rows != 2048
):
    p.error(
        "attention replay requires64K,2048query chunks and diagnostic stop after at least3layers"
    )
if not 0 <= a.engram_prefetch_mib <= 1024:
    p.error("Engram prefetch must be0..1024MiB")
if not (1 <= a.expert_io_workers <= 32 and 1 <= a.expert_prefetch <= 32):
    p.error("expert IO workers and prefetch limit must be1..32")
if not 1 <= a.inference_seconds <= 600:
    p.error("inference seconds must be1..600")
if a.routed_fp4_decode != "scalar" and not a.routed_wmma:
    p.error("FP4 decoder requires routed WMMA")
if not 0 <= a.routed_stream_groups <= 32 or (
    a.routed_stream_groups and not a.routed_wmma
):
    p.error("streamed expert groups require routed WMMA and0..32experts/group")
if a.routed_small_batches and not a.routed_wmma:
    p.error("small routed batches require routed WMMA")
if a.decode_lru and not a.warm_fixed_base:
    p.error("decode LRU transition requires fixed warm prefill")
if a.compiled_fp4_indexer and not a.indexer_workspace_mib:
    p.error("compiled indexer QAT requires bounded index scoring")
if a.fused_index_scores and not a.indexer_workspace_mib:
    p.error("fused index scores require bounded index scoring")
if a.smoke_index_score_compare and (a.smoke_tokens < 2 or not a.fused_index_scores):
    p.error("index score comparison requires smoke tokens and fused score opt-in")
if a.stable_index_ties and not a.indexer_workspace_mib:
    p.error("stable index ties require bounded index scoring")
if a.smoke_attention_compare and (
    a.smoke_tokens < 2 or not a.attention_prefill_chunk_rows
):
    p.error("attention comparison requires smoke tokens and attention query chunks")
if a.smoke_hc_split_compare and (a.smoke_tokens < 2 or not a.native_hc_split):
    p.error("HC split comparison requires smoke tokens and native split opt-in")
if a.smoke_hc_compare and (a.smoke_tokens < 2 or not a.fused_hc):
    p.error("HC comparison requires smoke tokens and fused HC opt-in")
if not 0 <= a.smoke_tokens <= 1024 or a.smoke_tokens >= a.tokens:
    p.error("smoke tokens must be0..1024and smaller than measured prefill")
if not 1 <= a.tokens <= 65553 or not 2 <= a.decode <= 128:
    p.error("bounded token/decode counts required")
path = a.report or Path(f"records/bulk-initial-{a.tokens}.json")
if path.exists():
    p.error("report must be new")


class LayerProbeComplete(Exception):
    pass


report = dict(
    stop_after_layers=a.stop_after_layers,
    status="loading",
    debugger_gdb=os.environ.get("DS41_GDB_ATTACHED") == "1",
    torch_version=torch.__version__,
    hip_version=torch.version.hip,
    requested_tokens=a.tokens,
    decode_tokens=a.decode,
    expert_gib=a.expert_gib,
    engram_prefetch_mib=a.engram_prefetch_mib,
    expert_io_workers=a.expert_io_workers,
    expert_prefetch=a.expert_prefetch,
    router_projection=a.router_projection,
    indexer_workspace_mib=a.indexer_workspace_mib,
    stable_index_ties=a.stable_index_ties,
    fused_index_scores=a.fused_index_scores,
    dense_chunk_rows=a.dense_chunk_rows,
    attention_prefill_chunk_rows=a.attention_prefill_chunk_rows,
    fused_hc=a.fused_hc,
    native_hc_split=a.native_hc_split,
    routed_wmma=a.routed_wmma,
    routed_fp4_decode=a.routed_fp4_decode,
    prefill_op_timing=a.prefill_op_timing,
    attention_projection_timing=a.attention_projection_timing,
    attention_score_reuse=a.attention_score_reuse,
    compressor_projection=a.compressor_projection,
    attention_replay_probe_requested=a.attention_replay_probe,
    compiled_fp4_indexer=a.compiled_fp4_indexer,
    routed_small_batches=a.routed_small_batches,
    profile_decode_requested=a.profile_decode,
    decode_lru=a.decode_lru,
    release_prefill_workspace=a.release_prefill_workspace,
    routed_chunk_rows=a.routed_chunk_rows,
    routed_stream_groups=a.routed_stream_groups,
    suffix_prefill=a.suffix_prefill,
    scope=(
        "direct initial-prefill pilot; experimental unqualified external FP2S expert storage with canonical dense/attention/Engram storage; experimental full-GEMM/fused-attention accumulation; no global quality claim"
        if a.experimental_external_base is not None
        else "direct initial-prefill pilot; original native weight storage, experimental full-GEMM/fused-attention accumulation; no global quality claim"
    ),
    layers=[],
)


def process_io():
    return {
        key: int(value)
        for key, value in (
            line.split(":", 1)
            for line in Path("/proc/self/io").read_text().splitlines()
        )
    }


def memory_sample():
    system = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in (
            "MemTotal",
            "MemAvailable",
            "MemFree",
            "Cached",
            "Unevictable",
            "Mlocked",
            "SwapTotal",
            "SwapFree",
        ):
            system[key + "_bytes"] = int(value.split()[0]) * 1024
    process = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("VmRSS", "VmLck", "VmPin", "VmSwap", "RssAnon", "RssFile"):
            process[key + "_bytes"] = int(value.split()[0]) * 1024
    drm = {}
    for name in ("gtt_used", "gtt_total", "vram_used", "vram_total"):
        path = Path("/sys/class/drm/card0/device") / ("mem_info_" + name)
        if path.exists():
            drm[name + "_bytes"] = int(path.read_text())
    return dict(
        system=system,
        process=process,
        drm=drm,
        torch_allocated_bytes=torch.cuda.memory_allocated(),
        torch_reserved_bytes=torch.cuda.memory_reserved(),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope="Torch counters exclude external mapped weights; process/kernel counters may account shared pages differently",
    )


report["execution_source_sha256"] = {
    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (
        Path(__file__),
        Path("python/ds41_model.py"),
        Path("python/ds41_indexer.py"),
        Path("python/ds41_index_topk.py"),
        Path("python/ds41_indexer_score.py"),
        Path("build/libds41_indexer_score_probe.so"),
        Path("python/ds41_hc_fused.py"),
        Path("python/ds41_hc_split.py"),
        Path("build/libds41_hc_split.so"),
        Path("python/ds41_compiled.py"),
        Path("python/ds41_gpu_experts.py"),
        Path("python/ds41_external_base.py"),
        Path("python/ds41_source_proof.py"),
        Path("python/ds41_routed_wmma.py"),
        Path("python/ds41_routed_gemv.py"),
        Path("python/ds41_attention_kernel.py"),
        Path("python/ds41_suffix_prefill.py"),
        Path("build/libds41_routed_wmma_probe.so"),
        Path("build/libds41_routed_gemv_probe.so"),
        Path("build/libds41_mapped_weights.so"),
    )
}


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


save()
started = time.monotonic()
store = None
if a.warm_fixed_base and a.experimental_external_base is None:
    p.error("fixed-base warming requires explicit external precision experiment")
if a.experimental_external_base is not None:
    from ds41_checkpoint import NativeCheckpoint
    from ds41_external_base import ExternalCompactStore

    catalog = NativeCheckpoint("cache/official-1017.sqlite")
    try:
        store = ExternalCompactStore(
            a.external_store,
            release=a.experimental_external_base,
            source_identity=catalog.metadata["source_identity"],
        )
    finally:
        catalog.close()
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=a.tokens + a.decode + int(a.profile_decode),
    sidecars=store,
    expert_budget=a.expert_gib << 30,
    expert_io_workers=a.expert_io_workers,
    expert_prefetch_limit=a.expert_prefetch,
    context_budget=4 << 30,
    stable_routing=True,
    ordered_hc=True,
    fused_hc=a.fused_hc,
    native_hc_split=a.native_hc_split,
    native_linear_kernel="fp4_integer_fp8_vector",
    bulk_prefill_gemm=True,
    fused_sparse_attention=True,
    suffix_prefill=a.suffix_prefill,
    batched_engram=True,
    dense_vendor_budget=1 << 30,
    expert_vendor_workspace=512 << 20,
    indexer_workspace=a.indexer_workspace_mib << 20,
    stable_index_ties=a.stable_index_ties,
    fused_index_scores=a.fused_index_scores,
    dense_prefill_chunk_rows=a.dense_chunk_rows,
    attention_prefill_chunk_rows=a.attention_prefill_chunk_rows,
)
handles = []
prefill_profiles = None
watchdog = InferenceDeadline(
    a.inference_seconds, event_path=path.with_name(path.stem + "-deadline.json")
)
report["hard_inference_timeout_seconds"] = a.inference_seconds
try:
    if a.compressor_projection:
        runtime.set_compressor_projection(True)
    if a.attention_score_reuse:
        runtime.set_attention_score_reuse(True)
    if a.attention_replay_probe:
        from attention_replay_probe import AttentionReplayProbe

        def publish_attention_probe(value):
            report["attention_replay_probe"] = value
            save()

        runtime.fused_attention.function = AttentionReplayProbe(
            runtime.fused_attention.function,
            scale=runtime.model.layers[2].attn.base.softmax_scale,
            publish=publish_attention_probe,
        )
    if a.compiled_fp4_indexer:
        from ds41_indexer_quantizer import CompiledIndexerQuantizer

        if not runtime.query_indexers or runtime.helpers.fp4_block_size != 32:
            raise ValueError("compiled indexer QAT requires query indexers and block32")
        quantizer = CompiledIndexerQuantizer()
        prepared = []
        prepare_started = time.monotonic()
        with torch.inference_mode(), torch.cuda.device(runtime.device), torch.device(
            f"cuda:{runtime.device}"
        ):
            heads = runtime.query_indexers[0].base().n_local_heads
            for shape in (
                (1, 1, 128),
                (1, 1, heads, 128),
                (1, a.tokens, heads, 128),
                (1, max(1, a.tokens // 2), 128),
                (1, a.tokens, 128),
            ):
                value = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
                quantizer(value, 32, True)
                torch.cuda.synchronize()
                prepared.append(shape)
                del value
        for indexer in runtime.query_indexers:
            indexer.activation_quantizer = quantizer
        report["compiled_fp4_indexer_preparation"] = dict(
            seconds=time.monotonic() - prepare_started,
            shapes=prepared,
            scope="dynamic flat128 source QAT; single-row and multirow preparation outside inference",
        )
    if a.router_projection:
        router_started = time.monotonic()
        runtime.set_router_projection(a.router_projection)
        report["router_prepare_seconds"] = time.monotonic() - router_started
    if a.engram_prefetch_mib:
        runtime.set_engram_prefetch(a.engram_prefetch_mib << 20)
    if a.routed_wmma:
        runtime.enable_routed_wmma(
            chunk_rows=a.routed_chunk_rows,
            small_batches=a.routed_small_batches,
            fp4_decode=a.routed_fp4_decode,
            stream_groups=a.routed_stream_groups,
        )
    if store is not None:

        def import_progress(done, total):
            report.update(
                status="verifying_external_base",
                verified_experts=done,
                total_experts=total,
            )
            save()

        report["external_base"] = runtime.assign_experimental_external_base(
            progress=import_progress, reuse_source_verification=not a.reverify_source
        )
        if a.warm_fixed_base:
            snapshot = runtime.precision_manifest.snapshot()
            size = runtime.pool._compact_bytes(snapshot.version(("main", 0, 0)))[0]
            # Reserve an entire layer's selected payload for streaming cold experts
            # while soft preferences protect the fixed warm subset from scan thrash.
            reserve = 384 * size
            per_layer = max(0, min(384, (runtime.pool.budget - reserve) // (40 * size)))
            preferred = [
                snapshot.version(("main", layer, expert))
                for layer in range(40)
                for expert in range(per_layer)
            ]
            runtime.pool.set_preferred_versions(preferred)
            touch_checksum = 0
            for offset, version in enumerate(preferred):
                with runtime.pool.acquire_version(
                    version, wait_for_inflight=True
                ) as lease:
                    # Materialize GPU access during weight loading, rather than
                    # hiding mapped-page first-touch inside a claimed hot run.
                    for name in ("w1", "w3", "w2"):
                        touch_checksum ^= int(
                            getattr(lease._version.module, name).packed.sum().item()
                        )
                if (offset + 1) % 384 == 0:
                    warm_memory = memory_sample()
                    report.update(
                        status="warming_external_base",
                        warmed_experts=offset + 1,
                        warm_memory=warm_memory,
                    )
                    if warm_memory["system"]["MemAvailable_bytes"] < 8 << 30:
                        raise MemoryError(
                            "physical headroom fell below8GiBduring weight warming"
                        )
                    save()
            report.update(
                fixed_warm_experts=len(preferred),
                fixed_warm_payload_bytes=len(preferred) * size,
                cold_layer_reservation_bytes=reserve,
                warm_gpu_touch_checksum=touch_checksum,
            )
            save()

    # Startup verification/weight warming is excluded; inference is capped at600s.
    def deadline(signum, frame):
        raise TimeoutError(f"{a.inference_seconds}-second inference budget exhausted")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(a.inference_seconds)
    watchdog.arm()
    torch.cuda.reset_peak_memory_stats()
    report["memory_before_inference"] = memory_sample()
    with torch.inference_mode():
        prompt = Path(
            "/home/llm-server/llm-lab/benchmarks/prompts/ds41/source-review-64k.txt"
        ).read_text()
        encoded = runtime.tokenizer.encode(prompt, add_special_tokens=True)
        if len(encoded) < a.tokens:
            raise ValueError("frozen source shorter than requested token count")
        if a.smoke_tokens:
            smoke_ids = torch.tensor([encoded[: a.smoke_tokens]], device="cuda")
            report["status"] = "startup_smoke"
            save()
            reference_scores = None
            if (
                a.smoke_attention_compare
                or a.smoke_hc_compare
                or a.smoke_hc_split_compare
                or a.smoke_index_score_compare
            ):
                configured_dense_rows = runtime.dense_vendor.chunk_rows
                # Hold GEMM batch geometry equal in both executions. Otherwise
                # the synthetic64-query tile also changes128-row GEMMs to64,
                # confounding attention tiling with vendor accumulation order.
                # The real64K run uses matched2048-row dense/query tiles.
                runtime.dense_vendor.chunk_rows = min(
                    configured_dense_rows, max(1, a.smoke_tokens // 2)
                )
                from ds41_quality import distribution_metrics

                configured = [
                    layer.attn.prefill_chunk_rows for layer in runtime.model.layers
                ]
                if a.smoke_attention_compare:
                    for layer in runtime.model.layers:
                        layer.attn.prefill_chunk_rows = 0
                if a.smoke_hc_compare:
                    runtime.set_fused_hc(False)
                if a.smoke_hc_split_compare:
                    runtime.set_native_hc_split(False)
                if a.smoke_index_score_compare:
                    runtime.set_fused_index_scores(False)
                reference_first, prefill_score, _ = runtime.forward(smoke_ids, 0)
                prefill_score = prefill_score.cpu()
                _, decode_score, _ = runtime.forward(
                    torch.tensor([[int(reference_first)]], device="cuda"),
                    runtime.position,
                )
                reference_scores = (prefill_score, decode_score.cpu())
                runtime.reset()
                if a.smoke_attention_compare:
                    for layer, rows in zip(runtime.model.layers, configured):
                        layer.attn.prefill_chunk_rows = min(
                            rows, max(1, a.smoke_tokens // 2)
                        )
                if a.smoke_hc_compare:
                    runtime.set_fused_hc(True)
                if a.smoke_hc_split_compare:
                    runtime.set_native_hc_split(True)
                if a.smoke_index_score_compare:
                    runtime.set_fused_index_scores(True)
            torch.cuda.synchronize()
            smoke_started = time.monotonic()
            first, first_score, _ = runtime.forward(smoke_ids, 0)
            torch.cuda.synchronize()
            smoke_prefill = time.monotonic() - smoke_started
            smoke_started = time.monotonic()
            second, second_score, _ = runtime.forward(
                torch.tensor(
                    [[int(first if reference_scores is None else reference_first)]],
                    device="cuda",
                ),
                runtime.position,
            )
            torch.cuda.synchronize()
            report["startup_smoke"] = dict(
                tokens=a.smoke_tokens,
                prefill_seconds=smoke_prefill,
                single_decode_seconds=time.monotonic() - smoke_started,
                output_ids=[int(first), int(second)],
                decode_input_id=int(
                    first if reference_scores is None else reference_first
                ),
                scope="startup smoke only; decode teacher-forced during execution comparison; one sample is not throughput/quality qualification",
                expert_cache=runtime.pool.stats(),
            )
            if reference_scores is not None:
                comparison = [
                    distribution_metrics(reference_scores[0], first_score),
                    distribution_metrics(reference_scores[1], second_score),
                ]
                report["execution_smoke_comparison"] = dict(
                    positions=comparison,
                    matched_dense_chunk_rows=runtime.dense_vendor.chunk_rows,
                    attention_query_tiling=a.smoke_attention_compare,
                    hc_fusion=a.smoke_hc_compare,
                    hc_split=a.smoke_hc_split_compare,
                    index_scores=a.smoke_index_score_compare,
                    scope="same weight precision; two teacher-forced positions compare selected execution changes; not global model/quantization quality",
                )
                if a.smoke_attention_compare:
                    report["attention_chunk_smoke_comparison"] = report[
                        "execution_smoke_comparison"
                    ]
                save()
                if any(row["mean_total_variation"] > 0.02 for row in comparison):
                    raise RuntimeError("execution smoke exceeds provisional0.02TV gate")
                for layer, rows in zip(runtime.model.layers, configured):
                    layer.attn.prefill_chunk_rows = rows
                runtime.dense_vendor.chunk_rows = configured_dense_rows
            runtime.reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            report["memory_before_inference"] = memory_sample()
            save()
            signal.alarm(a.inference_seconds)
            watchdog.arm()
        ids = torch.tensor([encoded[: a.tokens]], device="cuda")
        report.update(
            status="prefill",
            loaded_seconds=time.monotonic() - started,
            actual_tokens=ids.numel(),
            source_identity=runtime.checkpoint.metadata["source_identity"],
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            input_ids_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        )
        prefill_loads_before = runtime.pool.stats()["loads"]
        prefill_io = process_io()
        prefill_started = time.monotonic()

        def pre(layer, inputs):
            report["layers"].append(
                dict(
                    layer=layer.layer_id,
                    entered_seconds=time.monotonic() - prefill_started,
                    memory=memory_sample(),
                )
            )
            save()

        def post(layer, inputs, output):
            report["layers"][-1]["submitted_seconds"] = (
                time.monotonic() - prefill_started
            )
            save()
            if a.stop_after_layers and layer.layer_id + 1 == a.stop_after_layers:
                if (
                    a.attention_replay_probe
                    and report["attention_replay_probe"]["status"] != "complete"
                ):
                    raise RuntimeError("attention replay did not reach all32 tiles")
                raise LayerProbeComplete()

        if runtime.suffix_prefill is not None:

            def suffix_progress(spec, phase):
                if spec.layer <= runtime.suffix_prefill.cut:
                    return
                if phase == "enter":
                    report.setdefault("suffix_layers", []).append(
                        dict(
                            layer=spec.layer,
                            queries=spec.queries,
                            entered_seconds=time.monotonic() - prefill_started,
                        )
                    )
                else:
                    report["suffix_layers"][-1]["submitted_seconds"] = (
                        time.monotonic() - prefill_started
                    )
                save()

            runtime.suffix_prefill.progress = suffix_progress
        for layer in runtime.model.layers:
            handles.extend(
                [
                    layer.register_forward_pre_hook(pre),
                    layer.register_forward_hook(post),
                ]
            )
        op_events = []
        if a.prefill_op_timing:
            report["prefill_operator_timing_scope"] = (
                "module callbacks; GPU stream spans include host/IO idle, not kernel busy time; "
                "suffix attention is called directly and is not covered; HC/norm are outside these regions; "
                "indexer is nested inside attention, so do not sum those spans; "
                "CPU submissions are retained if inference is interrupted"
            )

            def timed_hooks(layer_id, name):
                active = []

                def before(module, inputs):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    active.append(
                        (
                            time.monotonic(),
                            start,
                            end,
                            runtime.pool.stats()["loads"],
                            [
                                list(x.shape)
                                for x in inputs
                                if isinstance(x, torch.Tensor)
                            ],
                            getattr(runtime.dense_vendor, "builds", 0),
                        )
                    )

                def after(module, inputs, output):
                    began, start, end, loads, shapes, builds = active.pop()
                    end.record()
                    values = dict(
                        layer=layer_id,
                        operator=name,
                        cpu_submission_seconds=time.monotonic() - began,
                        expert_loads=runtime.pool.stats()["loads"] - loads,
                        input_shapes=shapes,
                        dense_weight_builds=getattr(runtime.dense_vendor, "builds", 0)
                        - builds,
                    )
                    report.setdefault("prefill_operator_timings", []).append(values)
                    op_events.append((values, start, end))

                return before, after

            for layer in runtime.model.layers:
                for name, child in (
                    ("attention", layer.attn),
                    ("ffn", layer.ffn),
                    ("engram", layer.engram),
                    (
                        "indexer",
                        getattr(
                            getattr(layer.attn, "base", layer.attn), "indexer", None
                        ),
                    ),
                ):
                    if child is not None:
                        before, after = timed_hooks(layer.layer_id, name)
                        handles.extend(
                            (
                                child.register_forward_pre_hook(before),
                                child.register_forward_hook(after),
                            )
                        )
            if a.attention_projection_timing:
                for layer in runtime.model.layers:
                    base = getattr(layer.attn, "base", layer.attn)
                    for name in (
                        "wq_a",
                        "q_norm",
                        "wq_b",
                        "wkv",
                        "kv_norm",
                        "wo_a",
                        "wo_b",
                    ):
                        child = getattr(base, name, None)
                        if child is not None:
                            before, after = timed_hooks(
                                layer.layer_id, "attention." + name
                            )
                            handles.extend(
                                (
                                    child.register_forward_pre_hook(before),
                                    child.register_forward_hook(after),
                                )
                            )
        torch.cuda.synchronize()
        from torch._dynamo.utils import counters as compiler_counters

        if a.profile_prefill_layers:
            from checkpoint_profile import PrefillProfiles

            def publish_prefill_profile(value):
                report.setdefault("prefill_profiles", []).append(value)
                save()

            prefill_profiles = PrefillProfiles(
                runtime, a.profile_prefill_layers, path, publish_prefill_profile
            )
            report["instrumented_prefill"] = True
        report["compiler_stats_before_prefill"] = dict(compiler_counters["stats"])
        prefill_started = time.monotonic()
        token, logits, _ = runtime.forward(ids, 0)
        torch.cuda.synchronize()
        seconds = time.monotonic() - prefill_started
        if prefill_profiles is not None:
            prefill_profiles.close()
            prefill_profiles = None
        report.update(
            status="decode",
            compiler_stats_after_prefill=dict(compiler_counters["stats"]),
            prefill_seconds=seconds,
            prefill_tps=ids.numel() / seconds,
            memory_after_prefill=memory_sample(),
            prefill_expert_loads=runtime.pool.stats()["loads"] - prefill_loads_before,
            prefill_io_delta={
                key: value - prefill_io[key] for key, value in process_io().items()
            },
        )
        if a.prefill_op_timing:
            report["prefill_operator_timings"] = [
                dict(values, gpu_stream_span_seconds=start.elapsed_time(end) / 1000)
                for values, start, end in op_events
            ]
            report["prefill_operator_timing_scope"] = (
                "module callbacks; GPU stream spans include host/IO idle, not kernel busy time; "
                "suffix attention is called directly and is not covered; HC/norm are outside these regions"
            )
        for handle in handles:
            handle.remove()
        handles = []
        if runtime.suffix_prefill is not None:
            runtime.suffix_prefill.progress = None
        transition_started = time.monotonic()
        if a.decode_lru:
            runtime.pool.set_preferred_versions([])
        if a.release_prefill_workspace:
            torch.cuda.empty_cache()
        report["decode_transition"] = dict(
            seconds=time.monotonic() - transition_started,
            preferred_versions=runtime.pool.stats()["preferred_versions"],
            memory=memory_sample(),
            scope="explicit prefill/decode transition; outside per-token TPS, inside inference deadline",
        )
        output = [int(token)]
        times = []
        decode_loads = []
        decode_io = []
        for _ in range(a.decode - 1):
            next_ids = torch.tensor([[output[-1]]], device="cuda")
            torch.cuda.synchronize()
            step_loads = runtime.pool.stats()["loads"]
            step_io = process_io()
            step = time.monotonic()
            token, logits, _ = runtime.forward(next_ids, runtime.position)
            torch.cuda.synchronize()
            times.append(time.monotonic() - step)
            decode_loads.append(runtime.pool.stats()["loads"] - step_loads)
            decode_io.append(
                {key: value - step_io[key] for key, value in process_io().items()}
            )
            output.append(int(token))
            report.update(
                decode_steps=len(times),
                decode_seconds=sum(times),
                decode_tps=len(times) / sum(times),
                decode_step_expert_loads=decode_loads,
                decode_step_io_delta=decode_io,
            )
            save()
        report.update(
            status="complete",
            memory_after_decode=memory_sample(),
            output_ids=output,
            output_text=runtime.tokenizer.decode(output),
            decode_step_seconds=times,
            native_operators=runtime.native_kernel_stats(),
            compiled_indexer_quantizer=(
                quantizer.stats() if a.compiled_fp4_indexer else None
            ),
            dense_vendor=runtime.dense_vendor.stats(),
            expert_vendor=runtime.pool.transient_fp4.stats(),
            expert_cache=runtime.pool.stats(),
            checkpoint=runtime.checkpoint.stats(),
        )
        save()
        if a.profile_decode:
            from checkpoint_profile import ModuleLabels
            from collections import defaultdict
            import gzip
            import shutil

            report["status"] = "profiling_decode"
            save()
            profile_position = runtime.position
            profile_loads = runtime.pool.stats()["loads"]
            profile_ids = torch.tensor([[output[-1]]], device="cuda")
            profile_started = time.monotonic()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            ) as profile:
                labels = ModuleLabels(runtime.model)
                try:
                    profile_token, _, _ = runtime.forward(profile_ids, profile_position)
                    torch.cuda.synchronize()
                finally:
                    labels.close()
            profile_seconds = time.monotonic() - profile_started
            trace = path.with_name(path.stem + "-decode-trace.json")
            profile.export_chrome_trace(str(trace))
            with trace.open("rb") as source, gzip.open(
                str(trace) + ".gz", "wb"
            ) as target:
                shutil.copyfileobj(source, target)
            trace.unlink()
            with gzip.open(str(trace) + ".gz", "rt") as source:
                events = json.load(source)["traceEvents"]
            kernels = [
                event
                for event in events
                if event.get("cat") == "kernel" and event.get("ph") == "X"
            ]
            groups = defaultdict(lambda: dict(count=0, gpu_us=0.0))
            for event in kernels:
                groups[event["name"]]["count"] += 1
                groups[event["name"]]["gpu_us"] += event["dur"]
            report["decode_profile"] = dict(
                scope="one extra profiled decode; excluded from timed TPS/output IDs; GPU sums are not elapsed time",
                input_position=profile_position,
                output_id=int(profile_token),
                instrumented_seconds=profile_seconds,
                expert_loads=runtime.pool.stats()["loads"] - profile_loads,
                kernel_count=len(kernels),
                summed_gpu_kernel_ms=sum(e["dur"] for e in kernels) / 1000,
                aggregation="Chrome kernel records only; GPU user annotations excluded",
                trace=str(trace) + ".gz",
                kernel_groups=sorted(
                    [dict(kernel=name, **values) for name, values in groups.items()],
                    key=lambda row: row["gpu_us"],
                    reverse=True,
                ),
            )
            report["status"] = "complete"
            save()
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("layers", "expert_cache", "native_operators")
                }
            ),
            flush=True,
        )
except LayerProbeComplete:
    torch.cuda.synchronize()
    report.update(
        status="layer_probe_complete",
        compiler_stats_after_prefill=dict(compiler_counters["stats"]),
        diagnostic_only=True,
        completed_layers=a.stop_after_layers,
        partial_prefill_seconds=time.monotonic() - prefill_started,
        partial_prefill_expert_loads=runtime.pool.stats()["loads"]
        - prefill_loads_before,
        partial_prefill_io_delta={
            key: value - prefill_io[key] for key, value in process_io().items()
        },
        expert_cache=runtime.pool.stats(),
        native_operators=runtime.native_kernel_stats(),
        memory_after_probe=memory_sample(),
    )
    if a.prefill_op_timing:
        report["prefill_operator_timings"] = [
            dict(values, gpu_stream_span_seconds=start.elapsed_time(end) / 1000)
            for values, start, end in op_events
        ]
    save()
    print(
        json.dumps(
            dict(
                status=report["status"],
                seconds=report["partial_prefill_seconds"],
                layers=a.stop_after_layers,
            )
        ),
        flush=True,
    )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    report["failure_memory"] = memory_sample()
    if "prefill_started" in locals():
        report["elapsed_since_prefill_start_seconds"] = (
            time.monotonic() - prefill_started
        )
    save()
    raise
finally:
    signal.alarm(0)
    watchdog.cancel()
    if prefill_profiles is not None:
        prefill_profiles.close()
    for handle in handles:
        handle.remove()
    runtime.close()
    if store is not None:
        store.close()
