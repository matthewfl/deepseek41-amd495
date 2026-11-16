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
import math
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


def fit_prompt(base_url: str, target: int, text: str, timeout: float, model: str = "ds41") -> tuple[str, int]:
    """Count using the server tokenizer/template; do not assume chars/token."""
    def count(content):
        with post(base_url + "/v1/messages/count_tokens",
                  {"model": model, "messages": [{"role": "user", "content": content}],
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
    content = []
    response_id = None
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        event = json.loads(data)
        if event.get("id"):
            if response_id is not None and response_id != event["id"]:
                raise RuntimeError("stream changed response identity")
            response_id = event["id"]
        if event.get("error"):
            error = event["error"]
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            if first_token is None and any(delta.get(key) for key in
                                           ("content", "reasoning_content", "tool_calls")):
                first_token = time.monotonic() - started
    if error:
        raise RuntimeError(f"server failed request: {error}")
    if not finished or usage is None:
        raise RuntimeError("incomplete stream: final usage and [DONE] are required")
    return {"usage": usage, "time_to_first_token_s": first_token,
            "wall_s": time.monotonic() - started, "generated_text": "".join(content),
            "response_id": response_id}


def require_speculation(usage: dict) -> None:
    """Require native execution evidence, not merely a loaded draft model."""
    if usage.get("spec_decode_ran") is not True:
        raise RuntimeError("required speculation did not run: usage.spec_decode_ran must be true")
    rate = usage.get("accept_rate")
    if (type(rate) not in (int, float) or not math.isfinite(rate) or
            not 0 <= rate <= 1):
        raise RuntimeError("required speculation has invalid usage.accept_rate (expected finite 0..1)")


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
    decode_complete = prompt >= target and enough_output and decode_s > 0
    return {
        "requested_context_tokens": target,
        "actual_prompt_tokens": prompt,
        "committed_output_tokens": output,
        "spec_decode_ran": usage.get("spec_decode_ran"),
        "speculation_accept_rate": usage.get("accept_rate"),
        # Native HTTP exposes a ratio, not accepted/proposed integer counts.
        "speculation_accepted_tokens": None,
        "speculation_proposed_tokens": None,
        "requested_output_tokens": requested_output,
        "uncached_prompt": cold,
        "prefilled_tokens": prefilled,
        "cached_prefix_tokens": int(timing.get("cached_prefix_tokens", 0)),
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "prefill_tokens_per_s": prefilled / prefill_s if prefill_s > 0 else None,
        "decode_tokens_per_s": output / decode_s if decode_s > 0 else None,
        "decode_sample_complete": decode_complete,
        "cold_prefill_sample_complete": cold and prompt >= target and prefill_s > 0,
        "performance_sample_complete": cold and decode_complete and prefill_s > 0,
        **measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--model", default="ds41", choices=("ds41", "ds41-fast-2bit", "ds41-fast-1bit"))
    parser.add_argument("--context-tokens", type=int, default=65536)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--deadline", type=float, default=600, help="whole-run deadline in seconds")
    parser.add_argument("--require-speculation", action="store_true",
                        help="fail unless native usage confirms speculative decode and a valid acceptance rate")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt-file", type=Path, help="corpus repeated/cropped to requested length")
    source.add_argument("--continue-from", type=Path,
                        help="continue a saved conversation and require actual prefix reuse")
    parser.add_argument("--output", type=Path, required=True, help="JSON result file outside tracked source")
    args = parser.parse_args()
    if args.context_tokens < 1 or args.output_tokens < 2 or not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("positive context, at least two output tokens, and a finite positive deadline required")
    corpus = args.prompt_file.read_text() if args.prompt_file else (
        "This is a systems engineering notebook. Memory ownership, asynchronous disk reads, "
        "attention state, numerical precision and request scheduling interact during inference. "
        "Compare the tradeoffs carefully and describe practical ways to measure them.\n")
    if not corpus:
        parser.error("prompt corpus must not be empty")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "url": args.url,
              "concurrency": 1, "model": args.model, "deadline_s": args.deadline,
              "speculation_required": args.require_speculation}
    try:
        with deadline(args.deadline):
            if args.continue_from:
                previous = json.loads(args.continue_from.read_text())
                if not isinstance(previous.get("request_messages"), list) or not previous.get("generated_text"):
                    raise ValueError("continuation artifact must contain messages and generated text")
                messages = previous["request_messages"] + [
                    {"role": "assistant", "content": previous["generated_text"]},
                    {"role": "user", "content": "Continue your explanation."}]
                with post(args.url.rstrip("/") + "/v1/messages/count_tokens",
                          {"model": args.model, "messages": messages, "max_tokens": 1,
                           "temperature": 0, "reasoning_effort": "none"}, args.deadline) as response:
                    counted = int(json.load(response)["input_tokens"])
            else:
                content, counted = fit_prompt(args.url.rstrip("/"), args.context_tokens,
                                              corpus, args.deadline, args.model)
                messages = [{"role": "user", "content": content}]
            result["request_messages"] = messages
            result["continuation_requested"] = bool(args.continue_from)
            body = {"model": args.model, "messages": messages,
                    "max_tokens": args.output_tokens, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
            started = time.monotonic()
            with post(args.url.rstrip("/") + "/v1/chat/completions", body, args.deadline) as response:
                measured = read_stream(response, started)
            result.update(summarize(measured, args.context_tokens, args.output_tokens))
            result["count_endpoint_prompt_tokens"] = counted
            if args.require_speculation:
                require_speculation(measured["usage"])
            if args.continue_from and not result["cached_prefix_tokens"]:
                raise RuntimeError("continuation did not reuse any cached prefix")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        result.update(error=str(exc), performance_sample_complete=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("request_messages", "generated_text")}, indent=2))
    complete = (result.get("decode_sample_complete") and result.get("cached_prefix_tokens", 0) > 0
                if args.continue_from else result.get("performance_sample_complete"))
    return 0 if complete and not result.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
