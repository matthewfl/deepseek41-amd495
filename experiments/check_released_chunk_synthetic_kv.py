"""Released native weights/MTP with synthetic512-token KV; no initial prefill.

Checks numerical/state integration with the real streamed expert cache. Synthetic
KV/ngram/draft features are not a text-quality or full-context performance test.
No compact expert quantization, grouped expert WMMA or dense compute adapter.
"""

import argparse
import json
import os
from pathlib import Path
import signal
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
a = p.parse_args()
if not 1 <= a.inference_seconds <= 600:
    p.error("inference budget must be1..600seconds")
report = dict(
    status="running",
    phase="loading",
    scope=__doc__,
    prefix=512,
    debugger_gdb=os.environ.get("DS41_GDB_ATTACHED") == "1",
    inference_limit_seconds=a.inference_seconds,
    steps=[],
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
        max_context=640,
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
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(a.inference_seconds)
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
        r.position = context.position = 512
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
        transaction = r.begin_transaction()
        captures = {}
        if a.diagnose:

            def capture(name):
                def hook(module, args, output):
                    value = output[0] if isinstance(output, tuple) else output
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
        captures.clear()
        r.rollback_transaction(transaction)
        phase("batched_verification")
        loads = r.pool.stats()["loads"]
        torch.cuda.synchronize()
        began = time.monotonic()
        _, logits, features = r.forward(inputs, r.position, full_logits=True)
        r.seed_draft(features, 512)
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
            captures.clear()
            r.rollback_transaction(transaction)
            for layer in r.model.layers:
                layer.attn.chunk_index = None
            phase("original_index_chunk_diagnostic")
            _, baseline_logits, baseline_features = r.forward(
                inputs, r.position, full_logits=True
            )
            r.seed_draft(baseline_features, 512)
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
