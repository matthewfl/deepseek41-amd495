"""Standard OpenAI client against an explicitly launched local native server."""

import argparse
import concurrent.futures
import json
import time
import sys
import threading
import httpx
from openai import OpenAI, APIStatusError

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base-url", default="http://127.0.0.1:18041")
parser.add_argument("--mode-label", choices=("target", "mtp"), default="target")
parser.add_argument("--streams", type=int, choices=(1, 2, 4), default=2)
parser.add_argument("--expect-dense-gemm", action="store_true")
parser.add_argument("--expect-adaptive", action="store_true")
parser.add_argument("--expect-expert-gemm", action="store_true")
parser.add_argument("--expect-ordered-hc", action="store_true")
parser.add_argument("--expect-focused-capture", action="store_true")
parser.add_argument(
    "--expect-native-kernel",
    choices=(
        "reference",
        "fp8_tiled",
        "fp4_integer",
        "fp4_integer_fp8_tiled",
        "fp4_integer_fp8_vector",
    ),
)
args = parser.parse_args()
base = args.base_url.rstrip("/")
deadline = time.monotonic() + 600
started = time.monotonic()


def progress(stage, **fields):
    print(
        json.dumps(
            dict(
                stage=stage,
                elapsed_seconds=time.monotonic() - started,
                thread=threading.get_ident(),
                **fields
            )
        ),
        file=sys.stderr,
        flush=True,
    )


progress("waiting_for_readiness")
while True:
    try:
        if httpx.get(base + "/ready").status_code == 200:
            break
    except httpx.TransportError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("server did not become ready")
    time.sleep(0.25)
client = OpenAI(base_url=base + "/v1", api_key="local", timeout=120, max_retries=0)
progress("ready")
assert client.models.list().data[0].id == "ds41-adaptive"
plain = client.completions.create(
    model="ds41-adaptive",
    prompt="The capital of France is",
    max_tokens=3,
    temperature=0,
)
assert plain.choices[0].text == " Paris.", plain
progress("plain_completion_pass")
stream = client.completions.create(
    model="ds41-adaptive",
    prompt="The capital of Japan is",
    max_tokens=3,
    temperature=0,
    stream=True,
    stream_options={"include_usage": True},
)
chunks = list(stream)
text = "".join(c.choices[0].text for c in chunks if c.choices)
assert text == " Tokyo.", text
assert chunks[-1].usage.completion_tokens == 3
progress("stream_completion_pass")
chat = client.chat.completions.create(
    model="ds41-adaptive",
    messages=[{"role": "user", "content": "Reply with exactly OK."}],
    max_tokens=4,
    temperature=0,
)
assert chat.choices[0].message.role == "assistant"
assert chat.choices[0].message.content
progress("chat_completion_pass")


# Concurrent requests share the owner while preserving request state.
admission_retries = []


def run(prompt):
    while True:
        try:
            return request_chat(prompt)
        except APIStatusError as exc:
            if exc.status_code != 503 or "admission paused" not in str(exc):
                raise
            admission_retries.append(time.monotonic())
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def request_chat(prompt):
    request_started = time.monotonic()
    progress("chat_request_started")
    result = (
        client.chat.completions.create(
            model="ds41-adaptive",
            messages=[dict(role="user", content=prompt)],
            max_tokens=12,
            temperature=0,
        )
        .choices[0]
        .message.content
    )
    progress(
        "chat_request_finished", request_seconds=time.monotonic() - request_started
    )
    return result


# Short factual completions can end before four contexts coexist. Use longer
# generations and require exact agreement with sequential responses instead.
prompts = [
    "List the integers from 1 to 30, separated by commas.",
    "Write a Python function that returns the larger of two integers.",
]
if args.expect_dense_gemm:
    prompts = [
        prompt
        + (
            " This is for a careful introductory programming lesson. "
            "Keep the output readable, use conventional formatting, and avoid unnecessary "
            "commentary. The examples should be straightforward enough for a beginner "
            "to follow and check by hand."
        )
        for prompt in prompts
    ]
expected = [run(prompt) for prompt in prompts]
progress("sequential_references_pass")
peak_contexts = peak_admitted = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=args.streams) as pool:
    futures = [pool.submit(run, prompts[i % 2]) for i in range(args.streams)]
    while not all(f.done() for f in futures):
        observed = httpx.get(base + "/metrics").json()
        peak_admitted = max(peak_admitted, observed["admitted"])
        state = (observed.get("backend") or {}).get("request_state") or {}
        peak_contexts = max(peak_contexts, state.get("peak_contexts", 0))
        time.sleep(0.1)
    simultaneous = [f.result() for f in futures]
assert simultaneous == [expected[i % 2] for i in range(args.streams)], simultaneous
progress("concurrent_equivalence_pass")
for _ in range(30):
    observed = httpx.get(base + "/metrics").json()
    state = (observed.get("backend") or {}).get("request_state") or {}
    peak_contexts = max(peak_contexts, state.get("peak_contexts", 0))
    if peak_contexts >= args.streams + 1:
        break
    time.sleep(0.1)
assert peak_contexts >= args.streams + 1, (
    "did not observe simultaneous runtime contexts",
    peak_contexts,
)
cancelled_before = httpx.get(base + "/metrics").json()["finished"].get("cancelled", 0)
with client.completions.create(
    model="ds41-adaptive",
    prompt="Write an extended story about a journey.",
    max_tokens=64,
    temperature=0,
    stream=True,
) as stream:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].text:
            break
# A disconnected HTTP stream must retire its GPU context after current work.
for _ in range(240):
    stats = httpx.get(base + "/metrics").json()
    if (
        stats["admitted"] == 0
        and stats["finished"].get("cancelled", 0) > cancelled_before
        and stats["backend"]["request_state"]["contexts"] == 1
        and stats["backend"]["request_state"]["checkpoints"] == 0
        and stats["backend"]["pool"]["pinned_versions"] == 0
        and stats["backend"]["pool"]["inflight_events"] == 0
    ):
        break
    time.sleep(0.25)
else:
    raise AssertionError(("HTTP disconnect did not retire request", stats))
if args.expect_adaptive:
    for _ in range(40):
        stats = httpx.get(base + "/metrics").json()
        backend = stats["backend"]
        if (
            backend["retention"]["active_requests"] == 0
            and backend["sample_transactions"]["transactions"] == 0
            and backend["idle_calibration"]["last"].get("reason") != "foreground"
        ):
            break
        time.sleep(0.25)
    assert backend["retention"]["active_requests"] == 0, backend
    assert backend["retention"]["retained_rows"] == 0, backend
    assert backend["sample_transactions"]["reserved_bytes"] == 0, backend
    assert backend["sample_transactions"]["charged_bytes"] == 0, backend
    assert backend["idle_calibration"]["errors"] == 0, backend
    assert not backend["idle_calibration"]["publication_authorized"], backend
    if args.mode_label == "mtp":
        assert backend["sample_transactions"]["committed_samples"] > 0, backend

generation = stats["backend"]["generation"]
if args.expect_native_kernel:
    assert stats["backend"]["native_linear_kernel"] == args.expect_native_kernel, stats
    if args.expect_native_kernel == "fp4_integer_fp8_vector":
        dense_ops = stats["backend"]["native_operators"]["dense"]
        assert dense_ops["fp8_vector_calls"] > 0, dense_ops
expected_mode = "native_mtp_greedy" if args.mode_label == "mtp" else "target_greedy"
assert generation["mode"] == expected_mode, generation
if args.mode_label == "mtp":
    assert generation["draft_blocks"] > 0, generation
if args.expect_dense_gemm:
    dense = stats["backend"]["dense_vendor"]
    assert dense["grouped"] and dense["calls"] > 0, dense
    assert dense["resident_payload_bytes"] <= dense["budget_bytes"], dense
    assert dense["peak_workspace_bytes"] <= dense["workspace_budget_bytes"], dense
    routing = stats["backend"]["routing"]
    assert routing == dict(
        stable_ties=True, projection="source_f32", normalization="source_sum"
    ), routing
if args.expect_expert_gemm:
    expert = stats["backend"]["expert_vendor"]
    assert expert["grouped"] and expert["calls"] > 0, expert
    assert not expert["active"], expert
    assert expert["peak_workspace_bytes"] <= expert["budget_bytes"], expert
if args.expect_ordered_hc:
    hc = stats["backend"]["hc_projection"]
    assert hc["mode"] == "ordered_fp32_fma64" and hc["calls"] > 0, hc
if args.expect_focused_capture:
    samples = stats["backend"]["samples"]
    assert samples["calibration_focus"] and samples["accepted"] > 0, samples
    assert len(samples["focus_targets"]) <= 40, samples
    assert samples["charged_bytes"] <= samples["budget_bytes"], samples
    if args.expect_adaptive:
        promotions = stats["backend"]["native_promotions"]
        assert (
            promotions["quality_ranked"] and promotions["direction"] == "native_only"
        ), promotions
print(
    json.dumps(
        dict(
            status="PASS",
            completion=plain.choices[0].text,
            streamed_completion=text,
            chat_content=chat.choices[0].message.content,
            simultaneous_completions=simultaneous,
            sequential_concurrency_references=expected,
            usage=plain.usage.model_dump(),
            scheduler=stats,
            mode_label=args.mode_label,
            streams=args.streams,
            expected_expert_gemm=args.expect_expert_gemm,
            expected_dense_gemm=args.expect_dense_gemm,
            expected_adaptive=args.expect_adaptive,
            expected_ordered_hc=args.expect_ordered_hc,
            expected_focused_capture=args.expect_focused_capture,
            pressure_admission_retries=len(admission_retries),
            peak_contexts=peak_contexts,
            peak_admitted=peak_admitted,
            scope="Real localhost standard OpenAI client; JSON/SSE text/chat, concurrent requests and post-disconnect context/checkpoint retirement. Mode label is supplied by operator; not quality, TPS or mixed-tier acceptance.",
        ),
        indent=2,
    )
)
