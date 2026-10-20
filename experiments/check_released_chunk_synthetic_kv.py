"""Released native weights/MTP with synthetic resident KV; no initial prefill.

Checks numerical/state integration with the real streamed expert cache. Synthetic
KV/ngram/draft features are not a text-quality or full-context performance test.
No compact expert quantization. Grouped expert and derived dense compute kernels
are explicit opt-ins; source storage stays unchanged.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import time
import torch
import ds41_official_kernels as kernels
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", type=Path, default=Path("cache/official-1017.sqlite"))
p.add_argument(
    "--report", type=Path, default=Path("records/released-chunk-synthetic-kv.json")
)
p.add_argument("--inference-seconds", type=int, default=240)
p.add_argument("--diagnose", action="store_true")
p.add_argument("--diagnose-original-index", action="store_true")
p.add_argument("--warm-reference", action="store_true")
p.add_argument("--routed-wmma", action="store_true")
p.add_argument("--routed-small-batches", action="store_true")
p.add_argument("--routed-small-gemv", action="store_true")
p.add_argument("--routed-fp4-decode", choices=("scalar", "pair"), default="scalar")
p.add_argument("--routed-decode", choices=("gemv", "wmma"), default="gemv")
p.add_argument("--profile", action="store_true")
p.add_argument("--fixed-dense", action="store_true")
p.add_argument("--router-projection", choices=("f32", "bf16_triton"))
p.add_argument("--prefix", type=int, choices=(512, 65536), default=512)
p.add_argument("--input-report", type=Path)
a = p.parse_args()
if a.report.exists():
    p.error("report exists; choose a new --report")
input_case = None if a.input_report is None else json.loads(a.input_report.read_text())
if input_case is not None and input_case.get("prefix") != a.prefix:
    p.error("input report must have the same synthetic prefix")
if not 1 <= a.inference_seconds <= 600:
    p.error("inference budget must be1..600seconds")
if a.routed_fp4_decode != "scalar" and not a.routed_wmma:
    p.error("FP4 decoder requires routed WMMA")
if a.routed_small_gemv and not (
    a.routed_wmma and a.routed_small_batches and a.routed_decode == "gemv"
):
    p.error("small GEMV requires routed WMMA, small batches and GEMV decode")
if a.routed_small_batches and not a.routed_wmma:
    p.error("small routed batches require routed WMMA")
if a.routed_decode == "wmma" and not (a.routed_wmma and a.routed_small_batches):
    p.error("WMMA decode requires routed WMMA and small-batch admission")
if a.diagnose_original_index and not a.diagnose:
    p.error("original index comparison requires diagnosis")
if a.profile and a.diagnose:
    p.error("choose operator diagnosis or warm profiling in one run")
report = dict(
    status="running",
    phase="loading",
    scope=__doc__,
    prefix=a.prefix,
    debugger_gdb=os.environ.get("DS41_GDB_ATTACHED") == "1",
    inference_limit_seconds=a.inference_seconds,
    steps=[],
    routed_wmma=a.routed_wmma,
    routed_small_batches=a.routed_small_batches,
    routed_small_gemv=a.routed_small_gemv,
    routed_fp4_decode=a.routed_fp4_decode,
    routed_decode=a.routed_decode,
    fixed_dense=a.fixed_dense,
    router_projection=a.router_projection,
    synthetic_seed=4951017,
    input_report=None if a.input_report is None else str(a.input_report),
)


def save():
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def phase(name):
    report["phase"] = name
    save()
    print(name, flush=True)


def deadline(signum, frame):
    raise TimeoutError("bounded released-weight inference deadline")


save()
r = None
handles = []
try:
    torch.set_num_threads(32)
    torch.manual_seed(4951017)
    started = time.monotonic()
    r = TargetRuntime(
        a.catalog,
        max_context=a.prefix + 128,
        context_budget=2 << 30,
        expert_budget=48 << 30,
        mtp=True,
        stable_routing=True,
        ordered_hc=True,
        fused_hc=True,
        native_hc_split=True,
        native_linear_kernel="fp4_integer_fp8_vector",
        fused_sparse_attention=True,
        selected_kv=True,
        indexer_workspace=128 << 20,
        stable_index_ties=True,
        fused_index_scores=True,
        batched_chunk_index=True,
        progress=lambda message: print(message, flush=True),
    )
    report["loaded_seconds"] = time.monotonic() - started
    report["source_identity"] = r.checkpoint.metadata["source_identity"]
    if (
        input_case is not None
        and input_case.get("source_identity") != report["source_identity"]
    ):
        raise ValueError("input report checkpoint identity differs")
    if a.routed_wmma:
        r.enable_routed_wmma(
            small_batches=a.routed_small_batches,
            decode=a.routed_decode == "gemv",
            small_gemv=a.routed_small_gemv,
            fp4_decode=a.routed_fp4_decode,
        )
    if a.router_projection:
        phase("router_projection_prepare")
        router_started = time.monotonic()
        r.set_router_projection(a.router_projection)
        report["router_prepare_seconds"] = time.monotonic() - router_started
        report["router_projection_identity"] = r.pool.ops.router_projection_identity
        report["router_observed_dtypes"] = {}
        from ds41_dense import NativeGate

        def observe_router(module, args):
            dtype = str(args[0].dtype)
            counts = report["router_observed_dtypes"]
            counts[dtype] = counts.get(dtype, 0) + 1

        for gate in r.model.modules():
            if isinstance(gate, NativeGate):
                handles.append(gate.register_forward_pre_hook(observe_router))
    if a.fixed_dense:
        # Probe-only cold binding, before contexts/transactions or execution.
        # Production serving exposure requires this integrated numerical gate.
        from ds41_checkpoint import NativeLinear
        from ds41_dense import GroupedOutputProjection
        from ds41_grouped_decode import GroupedDecode

        fixed = GroupedDecode(
            16 << 30, ops=r.pool.ops, mode="bmm", max_rows=5, compute_rows=5
        )
        r.grouped_decode = fixed
        bound = []
        for name, child in r.model.named_modules():
            if isinstance(child, GroupedOutputProjection):
                child.decode_executor = fixed
                bound.append(name)
            elif (
                isinstance(child, NativeLinear)
                and child.bits == 8
                and "indexer" not in name.split(".")
            ):
                leaf = name.rsplit(".", 1)[-1]
                if leaf in ("wq_b", "wo_b") or (
                    "shared_experts" in name.split(".") and leaf in ("w1", "w2", "w3")
                ):
                    child.decode_executor = fixed
                    bound.append(name)
        report["fixed_dense_bindings"] = bound
        r.pool.ops.grouped_decode_identity = dict(
            mode="probe_fixed_bmm",
            compute_rows=5,
            dense_scope="attention_wq_b_wo_b_and_shared_experts",
            experimental=True,
        )
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(a.inference_seconds)
    # Isolate synthetic data from any RNG consumption during model/backend init.
    torch.manual_seed(report["synthetic_seed"])
    phase("synthetic_state")
    with torch.inference_mode(), torch.device("cuda"):
        context = r._contexts.contexts[0]
        for child, name, _ in r._contexts.slots:
            value = getattr(child, name)
            if name == "window_kv_cache":
                value.normal_(0, 0.1)
                kernels.act_quant(value, 32, "ue8m0", torch.float8_e8m0fnu, True)
            elif name == "compress_kv_cache":
                value.normal_(0, 0.1)
                kernels.fp4_act_quant(value, 16, True, scale_dtype=torch.float8_e4m3fn)
            elif name == "k_cache":
                value.normal_(0, 0.1)
                kernels.fp4_act_quant(value, 32, True)
            elif name == "cache" and value.dtype == torch.int64:
                value.random_(0, r.args.engram_compressed_vocab_size)
        r.position = context.position = a.prefix
        feature_width = r.args.dim * len(r.args.dspark_target_layer_ids)
        hidden = (
            torch.randn(1, r.args.window_size, feature_width, dtype=torch.bfloat16)
            * 0.1
        )
        r.seed_draft(hidden, initial_tail=True)
        last = hidden[:, -1:].contiguous()
        known = torch.tensor(
            [
                r.tokenizer.encode("The capital of France is", add_special_tokens=True)[
                    -1
                ]
            ],
            dtype=torch.int64,
        )
        phase("real_mtp_draft")
        draft = tuple(value.clone() for value in r.draft(known, last))
        inputs = draft[0][:, :5].contiguous()
        if input_case is not None:
            tokens = input_case.get("input_ids")
            if (
                not isinstance(tokens, list)
                or len(tokens) != 1
                or len(tokens[0]) != 5
                or any(
                    type(token) is not int or not 0 <= token < r.args.vocab_size
                    for token in tokens[0]
                )
                or tokens[0][0] != int(known.item())
            ):
                raise ValueError(
                    "input report needs five valid token IDs starting with the known token"
                )
            inputs = torch.tensor(tokens, dtype=torch.int64, device="cuda")
        report["input_ids"] = inputs.detach().cpu().tolist()
        digest = hashlib.sha256()
        for index, (child, name, _) in enumerate(r._contexts.slots):
            value = getattr(child, name)
            digest.update(f"{index}:{name}:{tuple(value.shape)}:{value.dtype}".encode())
            digest.update(
                value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
        report["synthetic_state_sha256"] = digest.hexdigest()
        expected_digest = (
            None if input_case is None else input_case.get("synthetic_state_sha256")
        )
        if (
            expected_digest is not None
            and expected_digest != report["synthetic_state_sha256"]
        ):
            raise ValueError("synthetic request state differs from input report")
        transaction = r.begin_transaction()
        captures = {}
        norm_inputs = {}
        if a.diagnose:

            def capture(name):
                def hook(module, args, output):
                    value = output[0] if isinstance(output, tuple) else output
                    if name.endswith(".ffn_norm"):
                        norm_inputs.setdefault(name, []).append(
                            args[0].detach().clone()
                        )
                    captures.setdefault(name, []).append(value.detach().clone())

                return hook

            for i, layer in enumerate(r.model.layers):
                for name, child in (
                    ("attention", layer.attn),
                    ("ffn_norm", layer.ffn_norm),
                    ("ffn", layer.ffn),
                    ("layer", layer),
                ):
                    handles.append(child.register_forward_hook(capture(f"{i}.{name}")))
                if layer.engram is not None:
                    handles.append(
                        layer.engram.register_forward_hook(capture(f"{i}.engram"))
                    )
                    handles.append(
                        layer.engram.embed.register_forward_hook(
                            capture(f"{i}.engram_embed")
                        )
                    )
                if i < 2:
                    for name in (
                        "wq_a",
                        "q_norm",
                        "wq_b",
                        "wkv",
                        "kv_norm",
                        "wo_a",
                        "wo_b",
                    ):
                        handles.append(
                            getattr(layer.attn.base, name).register_forward_hook(
                                capture(f"{i}.attn.{name}")
                            )
                        )
        reference_logits, reference_hidden = [], []
        phase("sequential_reference")
        loads = r.pool.stats()["loads"]
        began = time.monotonic()
        for index in range(5):
            pos = r.position
            _, logits, features = r.forward(inputs[:, index : index + 1], pos)
            r.seed_draft(features, pos)
            reference_logits.append(logits.clone())
            reference_hidden.append(features.clone())
            report["steps"].append(
                dict(
                    index=index,
                    seconds=time.monotonic() - began,
                    expert_loads=r.pool.stats()["loads"] - loads,
                )
            )
            save()
            print("reference row", index + 1, flush=True)
        torch.cuda.synchronize()
        report["sequential_seconds_including_cold_loads"] = time.monotonic() - began
        expected_logits = torch.stack(reference_logits, dim=1)
        expected_hidden = torch.cat(reference_hidden, dim=1)
        expected_buffers = [value.clone() for value in context.buffers]
        expected_captures = {
            name: torch.cat(values, dim=1) for name, values in captures.items()
        }
        expected_norm_inputs = {
            name: torch.cat(values, dim=1) for name, values in norm_inputs.items()
        }
        norm_inputs.clear()
        captures.clear()
        r.rollback_transaction(transaction)
        if a.warm_reference:
            phase("warm_sequential_reference")
            warm_logits, warm_features = [], []
            loads = r.pool.stats()["loads"]
            torch.cuda.synchronize()
            began = time.monotonic()
            for index in range(5):
                pos = r.position
                _, scores, row = r.forward(inputs[:, index : index + 1], pos)
                r.seed_draft(row, pos)
                warm_logits.append(scores)
                warm_features.append(row)
            torch.cuda.synchronize()
            report["warm_sequential"] = dict(
                seconds=time.monotonic() - began,
                expert_loads=r.pool.stats()["loads"] - loads,
                logits_exact=torch.equal(
                    torch.stack(warm_logits, dim=1), expected_logits
                ),
                features_exact=torch.equal(
                    torch.cat(warm_features, dim=1), expected_hidden
                ),
            )
            assert (
                report["warm_sequential"]["logits_exact"]
                and report["warm_sequential"]["features_exact"]
            ), "sequential replay drift"
            r.rollback_transaction(transaction)
            captures.clear()
            norm_inputs.clear()
        phase("batched_verification")
        loads = r.pool.stats()["loads"]
        torch.cuda.synchronize()
        began = time.monotonic()
        _, logits, features = r.forward(inputs, r.position, full_logits=True)
        r.seed_draft(features, a.prefix)
        torch.cuda.synchronize()
        report["chunk_seconds"] = time.monotonic() - began
        report["chunk_expert_loads"] = r.pool.stats()["loads"] - loads
        report["comparison"] = dict(
            logits_exact=torch.equal(logits, expected_logits),
            token_ids_exact=torch.equal(logits.argmax(-1), expected_logits.argmax(-1)),
            features_exact=torch.equal(features, expected_hidden),
            logit_nmse=float(
                (logits - expected_logits).square().sum()
                / expected_logits.square().sum().clamp_min(1e-30)
            ),
            changed_buffers=[
                i
                for i, (left, right) in enumerate(
                    zip(expected_buffers, context.buffers)
                )
                if not torch.equal(left.view(torch.uint8), right.view(torch.uint8))
            ],
        )
        report["batched_index_calls"] = sum(
            layer.attn.chunk_index.calls for layer in r.model.layers
        )
        save()
        qualified = (
            report["comparison"]["logits_exact"]
            and report["comparison"]["features_exact"]
            and not report["comparison"]["changed_buffers"]
        )
        if a.warm_reference and qualified and not a.diagnose:
            phase("warm_chunk_measurement")
            samples = []
            for _ in range(3):
                r.rollback_transaction(transaction)
                loads = r.pool.stats()["loads"]
                torch.cuda.synchronize()
                began = time.monotonic()
                _, warm_logits, warm_features = r.forward(
                    inputs, r.position, full_logits=True
                )
                r.seed_draft(warm_features, a.prefix)
                torch.cuda.synchronize()
                samples.append(
                    dict(
                        seconds=time.monotonic() - began,
                        expert_loads=r.pool.stats()["loads"] - loads,
                    )
                )
                assert torch.equal(warm_logits, expected_logits) and torch.equal(
                    warm_features, expected_hidden
                )
            report["warm_chunk"] = dict(
                samples=samples,
                median_seconds=statistics.median(
                    sample["seconds"] for sample in samples
                ),
                scope="five evaluated positions plus draft seeding; not accepted-output TPS",
            )
            save()
        if a.profile and qualified:
            from ds41_native import NativeOps

            phase("warm_operator_profiles")
            report["profiles"] = []
            original_linear, original_bf16 = NativeOps.linear, NativeOps.bf16_linear
            shapes = []

            def linear(self, x, scales, weight, weight_scales, *, bits):
                rows = x.numel() // x.shape[-1]
                shapes.append(
                    dict(kind=f"fp{bits}", rows=rows, n=weight.shape[0], k=x.shape[-1])
                )
                with torch.profiler.record_function(
                    f"native.fp{bits}.M{rows}.N{weight.shape[0]}.K{x.shape[-1]}"
                ):
                    return original_linear(
                        self, x, scales, weight, weight_scales, bits=bits
                    )

            def bf16(self, x, weight, *, output_dtype=torch.bfloat16):
                rows = x.numel() // x.shape[-1]
                shapes.append(
                    dict(
                        kind="bf16",
                        rows=rows,
                        n=weight.shape[0],
                        k=x.shape[-1],
                        output_dtype=str(output_dtype),
                    )
                )
                with torch.profiler.record_function(
                    f"native.bf16.M{rows}.N{weight.shape[0]}.K{x.shape[-1]}"
                ):
                    return original_bf16(self, x, weight, output_dtype=output_dtype)

            NativeOps.linear, NativeOps.bf16_linear = linear, bf16
            try:
                for rows in (1, 5):
                    r.rollback_transaction(transaction)
                    shapes.clear()
                    loads = r.pool.stats()["loads"]
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        record_shapes=True,
                    ) as profile:
                        _, profile_logits, profile_features = r.forward(
                            inputs[:, :rows].contiguous(),
                            r.position,
                            full_logits=rows > 1,
                        )
                        r.seed_draft(profile_features, a.prefix)
                        torch.cuda.synchronize()
                    assert torch.equal(
                        profile_logits,
                        expected_logits[:, 0] if rows == 1 else expected_logits,
                    )
                    assert (
                        r.pool.stats()["loads"] == loads
                    ), "profile included cold expert loading"
                    trace = a.report.with_name(a.report.stem + f"-{rows}-trace.json")
                    profile.export_chrome_trace(str(trace))
                    with gzip.open(str(trace) + ".gz", "wb") as output:
                        output.write(trace.read_bytes())
                    trace.unlink()
                    groups = defaultdict(lambda: dict(count=0, gpu_ms=0.0))
                    # ROCm also reports GPU-side user annotations as CUDA
                    # events. Count actual kernel records, avoiding nested
                    # record_function ranges that would double-count GPU time.
                    with gzip.open(str(trace) + ".gz", "rt") as source:
                        events = json.load(source)["traceEvents"]
                    for event in events:
                        if event.get("ph") == "X" and event.get("cat") == "kernel":
                            groups[event["name"]]["count"] += 1
                            groups[event["name"]]["gpu_ms"] += event["dur"] / 1000
                    report["profiles"].append(
                        dict(
                            rows=rows,
                            aggregation="Chrome kernel records only; GPU user annotations excluded",
                            trace=str(trace) + ".gz",
                            native_shapes=list(shapes),
                            kernel_count=sum(
                                group["count"] for group in groups.values()
                            ),
                            summed_gpu_ms=sum(
                                group["gpu_ms"] for group in groups.values()
                            ),
                            top_kernels=sorted(
                                [
                                    dict(name=name, **values)
                                    for name, values in groups.items()
                                ],
                                key=lambda item: item["gpu_ms"],
                                reverse=True,
                            )[:20],
                        )
                    )
                    save()
            finally:
                NativeOps.linear, NativeOps.bf16_linear = original_linear, original_bf16
        if a.diagnose:

            def differences():
                result = []
                for name, values in captures.items():
                    actual = torch.cat(values, dim=1)
                    expected = expected_captures[name]
                    if not torch.equal(actual, expected):
                        result.append(
                            dict(
                                operator=name,
                                nmse=float(
                                    (actual.float() - expected.float()).square().sum()
                                    / expected.float().square().sum().clamp_min(1e-30)
                                ),
                                nonexact_values=int((actual != expected).sum()),
                            )
                        )
                return result

            report["batched_index_differences"] = differences()
            # Save a bounded first-divergent norm case for isolated replay. No
            # checkpoint, expert weights, or KV cache is needed by that replay.
            for difference in report["batched_index_differences"]:
                name = difference["operator"]
                if name.endswith(".ffn_norm"):
                    layer = r.model.layers[int(name.split(".")[0])]
                    norm = layer.ffn_norm
                    capture_path = a.report.with_suffix(".norm.pt")
                    torch.save(
                        dict(
                            source_identity=report["source_identity"],
                            operator=name,
                            input=expected_norm_inputs[name].cpu(),
                            chunk_input=torch.cat(norm_inputs[name], dim=1).cpu(),
                            expected=expected_captures[name].cpu(),
                            chunk_output=torch.cat(captures[name], dim=1).cpu(),
                            weight=norm.weight.detach().cpu(),
                            eps=norm.eps,
                        ),
                        capture_path,
                    )
                    report["first_norm_capture"] = str(capture_path)
                    break
            captures.clear()
            norm_inputs.clear()
            if a.diagnose_original_index:
                r.rollback_transaction(transaction)
                original_indexers = [layer.attn.chunk_index for layer in r.model.layers]
                for layer in r.model.layers:
                    layer.attn.chunk_index = None
                phase("original_index_chunk_diagnostic")
                _, baseline_logits, baseline_features = r.forward(
                    inputs, r.position, full_logits=True
                )
                r.seed_draft(baseline_features, a.prefix)
                report["original_index_chunk"] = dict(
                    logits_exact=torch.equal(baseline_logits, expected_logits),
                    token_ids_exact=torch.equal(
                        baseline_logits.argmax(-1), expected_logits.argmax(-1)
                    ),
                    logit_nmse=float(
                        (baseline_logits - expected_logits).square().sum()
                        / expected_logits.square().sum().clamp_min(1e-30)
                    ),
                    differences=differences(),
                )
                for layer, indexer in zip(r.model.layers, original_indexers):
                    layer.attn.chunk_index = indexer
            save()
        r.rollback_transaction(transaction)
        r.commit_transaction(transaction)
        phase("draft_after_rollback")
        replay = r.draft(known, last)
        report["draft_replay_exact"] = all(
            torch.equal(left, right) for left, right in zip(draft, replay)
        )
        report["native_operators"] = r.native_kernel_stats()
        report["expert_cache"] = r.pool.stats()
        assert (
            report["comparison"]["logits_exact"]
            and report["comparison"]["features_exact"]
        )
        assert (
            not report["comparison"]["changed_buffers"] and report["draft_replay_exact"]
        )
        chunk_calls = report["batched_index_calls"]
        assert chunk_calls > 0, "batched index path did not execute"
        report["batched_index_calls"] = chunk_calls
        phase("closing")
    signal.alarm(0)
    r.close()
    r = None
    report.update(status="released_weight_synthetic_state_pass", phase="complete")
    save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
finally:
    signal.alarm(0)
    for handle in handles:
        handle.remove()
    if r is not None:
        r.close()
