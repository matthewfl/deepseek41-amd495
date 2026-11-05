#!/usr/bin/env python3
"""Two-stream HTTP acceptance and continued-conversation cache verification.

Run cold and continuation phases separately, each bounded to ten minutes.
This checks public behavior and finite API measurements, not internal logits.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import multiprocessing
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen
import uuid
from benchmark import deadline, fit_prompt, post, read_stream, summarize

SCREEN_PROTOCOL = "work-order-v1"


def finite_numbers(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite numerical API measurement")
    if isinstance(value, dict):
        for item in value.values():
            finite_numbers(item)
    elif isinstance(value, list):
        for item in value:
            finite_numbers(item)


def marker_screen(result, own_marker, other_marker):
    text = result.get("generated_text", "").casefold()
    return {"own_marker_recalled": own_marker.casefold() in text,
            "foreign_marker_absent": other_marker.casefold() not in text,
            "scope": "behavioral recall/leakage screen; failure alone does not diagnose KV corruption"}


def validate_runtime_result(result, target, continued=False, previous_prompt=0, require_speculation=False):
    if result.get("error"):
        raise ValueError(result["error"])
    finite_numbers(result)
    if not result.get("response_id"):
        raise ValueError("missing response identity")
    if result["actual_prompt_tokens"] < target or result["committed_output_tokens"] < 1:
        raise ValueError("missing requested context or committed output")
    if require_speculation:
        if result.get("spec_decode_ran") is not True:
            raise ValueError("required speculation did not run for this stream")
        rate = result.get("speculation_accept_rate")
        if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("required speculation has invalid acceptance rate")
    cached, prefilled = result["cached_prefix_tokens"], result["prefilled_tokens"]
    if cached + prefilled != result["actual_prompt_tokens"]:
        raise ValueError("cached and computed tokens do not account for the prompt")
    if continued:
        if cached < max(1, previous_prompt - 256) or prefilled > 1024:
            raise ValueError("continuation did not reuse the long prefix with a small suffix")
    elif cached:
        raise ValueError("cold request unexpectedly reused a prefix")


def validate_stream(result, own_marker, other_marker, target, continued=False, previous_prompt=0):
    validate_runtime_result(result, target, continued, previous_prompt)
    screen = marker_screen(result, own_marker, other_marker)
    if not screen["own_marker_recalled"]:
        raise ValueError("response did not recall its own conversation marker")
    if not screen["foreign_marker_absent"]:
        raise ValueError("response contains the other conversation's private marker")


def continuation_messages(entry):
    # Ask for a substantial answer so bounded output caps can keep both decoders
    # active. Do not repeat the identifier being recalled. This is an ordinary
    # work-order task, without a secrecy instruction that could cause refusal.
    return entry["request_messages"] + [
        {"role": "assistant", "content": entry["generated_text"]},
        {"role": "user", "content": (
            "Begin your answer with the work order identifier from the original instructions, "
            "exactly as written there. Then write at least 200 words explaining the "
            "work order's engineering notes: how explicit memory ownership, "
            "bounded workspaces, asynchronous reads, numerical precision and "
            "cancellation work together. Give concrete lifecycle examples and explain "
            "how this conversation's state stays isolated from other conversations.")},
    ]


def _request_worker(connection, release, url, messages, output_tokens, timeout, target,
                    ready=None):
    try:
        if ready is not None:
            ready.wait(timeout=min(timeout, 30))
        if not release.wait(timeout):
            raise TimeoutError('request release deadline expired')
        started = time.monotonic()
        body = {"model": "ds41", "messages": messages, "max_tokens": output_tokens,
                "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "reasoning_effort": "none"}
        with post(url + "/v1/chat/completions", body, timeout) as response:
            measured = read_stream(response, started)
        result = summarize(measured, target, output_tokens)
        result.update(request_started_monotonic=started, request_finished_monotonic=time.monotonic(),
                      request_messages=messages)
    except HTTPError as error:
        result = {"error": f"HTTP {error.code}: {error.read(4096).decode(errors='replace')}"}
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {error}"}
    try:
        connection.send(result)
    finally:
        connection.close()


class PairDeadlineExceeded(TimeoutError):
    def __init__(self, results, telemetry):
        super().__init__("two-stream phase exceeded its deadline; clients cancelled")
        self.results, self.telemetry = results, telemetry


def run_pair(url, messages, output_tokens, target, timeout):
    """Independent processes permit bounded cancellation even with SSE heartbeats."""
    context = multiprocessing.get_context("spawn")
    release = context.Event()
    workers, pipes, results = [], [], [None, None]
    telemetry = {"peak_active_requests": 0, "saw_two_decoding": False, "samples": []}
    expires = time.monotonic() + timeout
    try:
        for transcript in messages:
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=_request_worker,
                args=(writer, release, url, transcript, output_tokens, timeout, target), daemon=True)
            process.start()
            writer.close()
            workers.append(process)
            pipes.append(reader)
        release.set()
        while any(result is None for result in results):
            if time.monotonic() >= expires:
                raise TimeoutError("two-stream phase exceeded its deadline; clients cancelled")
            for index, pipe in enumerate(pipes):
                if results[index] is None and pipe.poll():
                    try:
                        results[index] = pipe.recv()
                    except EOFError:
                        results[index] = {"error": "request worker exited without a result"}
            try:
                with urlopen(url + "/metrics", timeout=min(.5, max(.01, expires-time.monotonic()))) as response:
                    snapshot = json.load(response)
                server = snapshot["server"]
                active = int(server.get("active_requests", 0))
                phase = str(server.get("phase", "")).casefold()
                telemetry["peak_active_requests"] = max(telemetry["peak_active_requests"], active)
                telemetry["saw_two_decoding"] |= active >= 2 and phase == "decode"
                telemetry["samples"].append({"elapsed_s": timeout-(expires-time.monotonic()),
                                             "active_requests": active, "phase": phase})
            except (OSError, ValueError, KeyError):
                pass
            if any(result is None for result in results):
                time.sleep(.1)
        return results, telemetry
    except TimeoutError as error:
        raise PairDeadlineExceeded(results, telemetry) from error
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join(1)
        for pipe in pipes:
            pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--context-tokens", type=int, default=65536)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--deadline", type=float, default=600)
    parser.add_argument("--require-speculation", action="store_true",
                        help="require actual speculative decode and finite acceptance on both streams")
    parser.add_argument("--continue-from", type=Path, help="directory of a completed cold pair")
    parser.add_argument("--output", type=Path, required=True, help="result directory outside tracked source")
    args = parser.parse_args()
    if args.context_tokens < 1 or args.output_tokens < 2 or not 0 < args.deadline <= 600:
        parser.error("positive context, output >=2, deadline <=600 required")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "url": args.url,
              "screen_protocol": SCREEN_PROTOCOL,
              "concurrency": 2, "deadline_s": args.deadline, "accepted": False,
              "speculation_required": args.require_speculation,
              "scope": "HTTP marker-isolation screen and finite API timings; internal logits not exposed"}
    try:
        started = time.monotonic()
        with deadline(args.deadline):
            previous = []
            if args.continue_from:
                previous = [json.loads((args.continue_from / f"stream-{key}.json").read_text()) for key in ("a", "b")]
                if any(not entry.get("runtime_passed") or not entry.get("generated_text") for entry in previous):
                    raise ValueError("continuation requires two completed cold conversations with valid runtime measurements")
                if any(entry.get("continuation_requested") for entry in previous):
                    raise ValueError("use the original cold pair for the continuation probe")
                recall_keys = [entry["recall_key"] for entry in previous]
                if any(key.casefold() in entry["generated_text"].casefold() for key,entry in zip(recall_keys,previous)):
                    raise ValueError("cold answer repeated the recall identifier; continuation probe would be primed")
                if any(entry.get("screen_protocol") != SCREEN_PROTOCOL for entry in previous):
                    raise ValueError("continuation requires a cold pair using the current work-order screen protocol")
                markers = recall_keys
                messages = [continuation_messages(entry) for entry in previous]
            else:
                nonce = uuid.uuid4().hex[:10]
                markers = [f"ORBIT_{nonce}_495A", f"MAPLE_{nonce}_495B"]
                recall_keys = [f"LANTERN_{uuid.uuid4().hex[:10]}_A", f"COPPER_{uuid.uuid4().hex[:10]}_B"]
                messages = []
                for marker,key in zip(markers,recall_keys):
                    corpus = (f"Conversation marker: {marker}. Work order identifier: {key}. "
                              "Use the work order identifier when asked in a later message. "
                              "These are engineering notes about memory ownership, bounded workspaces, "
                              "asynchronous reads and numerical precision. The initial answer should contain only the conversation marker.\n")
                    content, _ = fit_prompt(args.url.rstrip("/"), args.context_tokens, corpus, args.deadline)
                    messages.append([{"role": "user", "content": content +
                        "\nFor this acknowledgement return only the conversation marker; omit the work order identifier."}])
            results, telemetry = run_pair(args.url.rstrip("/"), messages, args.output_tokens,
                args.context_tokens, max(.1, args.deadline-(time.monotonic()-started)))
            report.update(telemetry)
            if all("request_started_monotonic" in result for result in results):
                report["http_request_overlap_s"] = max(0, min(result["request_finished_monotonic"] for result in results) -
                    max(result["request_started_monotonic"] for result in results))
            runtime_errors, behavioral_errors, behavioral_unassessed = [], [], []
            for index, result in enumerate(results):
                result["private_marker"] = markers[index]
                result["screen_protocol"] = SCREEN_PROTOCOL
                result["recall_key"] = recall_keys[index]
                result["continuation_requested"] = bool(previous)
                screen = marker_screen(result, markers[index], markers[1-index])
                screen["assessed"] = not result.get("error") and isinstance(result.get("generated_text"), str)
                screen["recall_identifier_unexposed_in_cold_answer"] = bool(previous) or recall_keys[index].casefold() not in result.get("generated_text", "").casefold()
                result["behavioral_screen"] = screen
                result["behavioral_screen_passed"] = (
                    screen["own_marker_recalled"] and screen["foreign_marker_absent"] and
                    screen["recall_identifier_unexposed_in_cold_answer"]
                ) if screen["assessed"] else None
                try:
                    validate_runtime_result(result, args.context_tokens, bool(previous),
                                            previous[index]["actual_prompt_tokens"] if previous else 0,
                                            require_speculation=args.require_speculation)
                    result["runtime_passed"] = True
                except (ValueError, KeyError) as error:
                    result["runtime_passed"] = False
                    runtime_errors.append(f"stream {index}: {error}")
                if not screen["assessed"]:
                    behavioral_unassessed.append(index)
                elif not result["behavioral_screen_passed"]:
                    behavioral_errors.append(f"stream {index}: marker recall/leakage screen failed; see response")
                result["acceptance_passed"] = bool(result["runtime_passed"] and result["behavioral_screen_passed"])
                (args.output / f"stream-{'ab'[index]}.json").write_text(json.dumps(result, indent=2) + "\n")
            if results[0].get("response_id") and results[0]["response_id"] == results[1].get("response_id"):
                runtime_errors.append("two requests returned the same response identity")
            if report["peak_active_requests"] < 2:
                runtime_errors.append("metrics did not witness two admitted active sequences")
            if previous and not report["saw_two_decoding"]:
                runtime_errors.append("cached continuation did not witness two active decoding sequences")
            report.update(runtime_errors=runtime_errors, behavioral_errors=behavioral_errors,
                          behavioral_unassessed=behavioral_unassessed,
                          runtime_passed=not runtime_errors,
                          behavioral_screen_passed=None if behavioral_unassessed else not behavioral_errors,
                          accepted=not runtime_errors and not behavioral_errors and not behavioral_unassessed,
                          continuation=bool(previous))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report["error"] = str(error)
        if isinstance(error, PairDeadlineExceeded):
            report.update(error.telemetry)
            for index, completed in enumerate(error.results):
                partial = completed or {"error": "deadline reached before stream completed",
                                        "request_messages": messages[index]}
                partial.update(private_marker=markers[index], recall_key=recall_keys[index],
                               continuation_requested=bool(args.continue_from), acceptance_passed=False)
                (args.output / f"stream-{'ab'[index]}.json").write_text(json.dumps(partial, indent=2) + "\n")
    report["wall_s"] = time.monotonic()-started
    (args.output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
