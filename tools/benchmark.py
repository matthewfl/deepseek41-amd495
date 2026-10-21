#!/usr/bin/env python3
"""Measure an already-running DS4.1 server through its HTTP API.

One invocation is one bounded request. Results distinguish uncached prompt work,
committed output tokens, executor timings, and client-observed latency.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import time
from urllib.request import Request, urlopen


@contextmanager
def deadline(seconds: float):
    def expired(_signum, _frame):
        raise TimeoutError(f"benchmark exceeded its {seconds:g} second deadline")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def post(url: str, body: dict, timeout: float):
    request = Request(url, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=timeout)


def fit_prompt(base_url: str, target: int, text: str, timeout: float) -> tuple[str, int]:
    """Count using the server tokenizer/template; do not assume chars/token."""
    def count(content):
        with post(base_url + "/v1/messages/count_tokens",
                  {"model": "ds41", "messages": [{"role": "user", "content": content}],
                   "max_tokens": 1, "temperature": 0, "reasoning_effort": "none"}, timeout) as response:
            return int(json.load(response)["input_tokens"])

    # The supplied corpus is repeated only when needed. Binary search avoids
    # transferring/tokenizing an exponentially larger text than the target.
    candidate = text
    for _ in range(24):
        if count(candidate) >= target:
            break
        candidate += candidate
    else:
        raise ValueError("prompt corpus could not reach requested token count")
    low, high = 0, len(candidate)
    best, tokens = candidate, count(candidate)
    while low <= high:
        middle = (low + high) // 2
        piece = candidate[:middle]
        size = count(piece)
        if size >= target:
            best, tokens, high = piece, size, middle - 1
        else:
            low = middle + 1
    return best, tokens


def read_stream(response, started: float) -> dict:
    usage = None
    first_token = None
    finished = False
    error = None
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        event = json.loads(data)
        if event.get("error"):
            error = event["error"]
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if first_token is None and any(delta.get(key) for key in
                                           ("content", "reasoning_content", "tool_calls")):
                first_token = time.monotonic() - started
    if error:
        raise RuntimeError(f"server failed request: {error}")
    if not finished or usage is None:
        raise RuntimeError("incomplete stream: final usage and [DONE] are required")
    return {"usage": usage, "time_to_first_token_s": first_token,
            "wall_s": time.monotonic() - started}


def summarize(measured: dict, target: int, requested_output: int) -> dict:
    usage = measured["usage"]
    timing = usage.get("timings", {})
    prompt = int(usage["prompt_tokens"])
    output = int(usage["completion_tokens"])
    prefilled = int(timing.get("prefilled_tokens", 0))
    prefill_s = float(timing.get("prefill_ms", 0)) / 1000
    decode_s = float(timing.get("decode_ms", 0)) / 1000
    cold = int(timing.get("cached_prefix_tokens", 0)) == 0 and prefilled == prompt
    enough_output = output >= requested_output
    return {
        "requested_context_tokens": target,
        "actual_prompt_tokens": prompt,
        "committed_output_tokens": output,
        "requested_output_tokens": requested_output,
        "uncached_prompt": cold,
        "prefilled_tokens": prefilled,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "prefill_tokens_per_s": prefilled / prefill_s if prefill_s > 0 else None,
        "decode_tokens_per_s": output / decode_s if decode_s > 0 else None,
        "performance_sample_complete": cold and prompt >= target and enough_output
                                       and prefill_s > 0 and decode_s > 0,
        **measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--context-tokens", type=int, default=65536)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--deadline", type=float, default=600, help="whole-run deadline in seconds")
    parser.add_argument("--prompt-file", type=Path, help="corpus repeated/cropped to requested length")
    parser.add_argument("--output", type=Path, required=True, help="JSON result file outside tracked source")
    args = parser.parse_args()
    if args.context_tokens < 1 or args.output_tokens < 2 or not 0 < args.deadline <= 600:
        parser.error("positive context, at least two output tokens, and deadline <=600s required")
    corpus = args.prompt_file.read_text() if args.prompt_file else (
        "This is a systems engineering notebook. Memory ownership, asynchronous disk reads, "
        "attention state, numerical precision and request scheduling interact during inference. "
        "Compare the tradeoffs carefully and describe practical ways to measure them.\n")
    if not corpus:
        parser.error("prompt corpus must not be empty")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "url": args.url,
              "concurrency": 1, "deadline_s": args.deadline}
    try:
        with deadline(args.deadline):
            content, counted = fit_prompt(args.url.rstrip("/"), args.context_tokens,
                                          corpus, args.deadline)
            body = {"model": "ds41", "messages": [{"role": "user", "content": content}],
                    "max_tokens": args.output_tokens, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
            started = time.monotonic()
            with post(args.url.rstrip("/") + "/v1/chat/completions", body, args.deadline) as response:
                measured = read_stream(response, started)
            result.update(summarize(measured, args.context_tokens, args.output_tokens))
            result["count_endpoint_prompt_tokens"] = counted
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        result.update(error=str(exc), performance_sample_complete=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result.get("performance_sample_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
