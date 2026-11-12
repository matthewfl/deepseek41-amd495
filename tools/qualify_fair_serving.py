#!/usr/bin/env python3
"""Opt-in per-client SSE progress qualification against a real four-slot server.

Measures payload events, not heartbeats or aggregate throughput. Each scenario
starts one decoder first, then submits the remaining clients after its first
payload. A long newcomer forces prefill/decode overlap. Client processes have a
whole-scenario deadline so SSE heartbeats cannot hide a hung request.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import random
import time
from urllib.error import HTTPError
from benchmark import post


def consume(response, started, progress):
    result = {"started": started, "payload_times": [], "text": "", "usage": None}
    done = False
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(f"stream error: {event['error']}")
        if event.get("usage"):
            result["usage"] = event["usage"]
        meaningful = False
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            meaningful |= any(delta.get(key) for key in ("content", "reasoning_content", "tool_calls"))
            result["text"] += delta.get("content") or ""
        if meaningful:
            result["payload_times"].append(time.monotonic())
            progress.set()
    result["finished"] = time.monotonic()
    if not done or result["usage"] is None or not result["payload_times"]:
        raise RuntimeError("missing generated payload, final usage, or DONE")
    return result


def worker(pipe, ready, url, messages, output_tokens, timeout, delay):
    started = None
    try:
        if not ready.wait(timeout):
            raise TimeoutError("anchor did not begin decoding")
        time.sleep(delay)
        started = time.monotonic()
        body = {"model": "ds41", "messages": messages, "max_tokens": output_tokens,
                "temperature": 0, "reasoning_effort": "none", "stream": True,
                "stream_options": {"include_usage": True}}
        with post(url + "/v1/chat/completions", body, timeout) as response:
            result = consume(response, started, ready)
    except HTTPError as exc:
        result = {"started": started, "error": f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}"}
    except Exception as exc:
        result = {"started": started, "error": f"{type(exc).__name__}: {exc}"}
    pipe.send(result)
    pipe.close()


def assess(results, max_gap):
    errors = []
    for index, result in enumerate(results):
        if result.get("error"):
            errors.append(f"client {index}: {result['error']}")
            continue
        times = result["payload_times"]
        gaps = [b-a for a, b in zip(times, times[1:])]
        result["first_payload_wait_s"] = times[0] - result["started"]
        result["max_payload_gap_s"] = max(gaps, default=0)
        if not result["usage"].get("completion_tokens", 0):
            errors.append(f"client {index}: no completion tokens")
        if result["max_payload_gap_s"] > max_gap:
            errors.append(f"client {index}: payload gap {result['max_payload_gap_s']:.3f}s exceeds {max_gap}s")
    # Completion alone is insufficient: the established decoder must actually
    # emit while a newcomer is still awaiting its first generated payload.
    if len(results) > 1 and not results[0].get("error"):
        windows = [(r["started"], r["payload_times"][0]) for r in results[1:]
                   if not r.get("error")]
        overlap = any(start < stamp < end for start, end in windows
                      for stamp in results[0]["payload_times"])
        if not overlap:
            errors.append("anchor made no observed decode progress during newcomer prefill/queue wait")
    return errors


def scenario(url, clients, seed, output_tokens, long_rows, timeout, max_gap):
    context = mp.get_context("spawn")
    anchor_started = context.Event()
    anchor_release = context.Event()
    anchor_release.set()
    rng = random.Random(seed)
    readers, processes = [], []
    results = [None] * clients
    expires = time.monotonic() + timeout
    try:
        for index in range(clients):
            marker = f"fairness-{seed}-{index}"
            notes = "" if index != 1 else "\n".join(
                f"Record {n}: owner {rng.randrange(1000000)}; asynchronous work must preserve request state."
                for n in range(long_rows))
            messages = [{"role": "user", "content": (
                f"Request {marker}. {notes}\nWrite a detailed numbered engineering guide with at least "
                "100 distinct points about testing concurrent inference servers. Explain each point. "
                "Begin immediately and continue until the output limit.")}]
            reader, writer = context.Pipe(duplex=False)
            event = anchor_release if index == 0 else anchor_started
            # The anchor's own first payload releases its peers, rather than a
            # fixed sleep that might submit them before decoding has begun.
            process = context.Process(target=_worker_anchor if index == 0 else worker,
                args=(writer, event, url, messages, output_tokens, timeout,
                      0 if index == 0 else rng.uniform(0, .15)) +
                     ((anchor_started,) if index == 0 else ()), daemon=True)
            process.start()
            writer.close()
            readers.append(reader)
            processes.append(process)
        while any(r is None for r in results):
            if time.monotonic() >= expires:
                break
            for index, reader in enumerate(readers):
                if results[index] is None and reader.poll():
                    try:
                        results[index] = reader.recv()
                    except EOFError:
                        results[index] = {"error": "worker exited without a result"}
            if results[0] is not None and results[0].get("error") and not anchor_started.is_set():
                for index in range(1,clients):
                    if results[index] is None:
                        results[index]={"error":"anchor failed before newcomer launch"}
                break
            time.sleep(.02)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
        for reader in readers:
            reader.close()
    results = [r if r is not None else {"error": "scenario deadline exceeded"} for r in results]
    errors = assess(results, max_gap)
    return {"clients": clients, "seed": seed, "results": results, "errors": errors, "passed": not errors}


def _worker_anchor(pipe, ready, url, messages, output_tokens, timeout, delay, signal):
    # Its release is already set; only real payload signals the newcomer event.
    class Gate:
        def wait(self, seconds):
            return ready.wait(seconds)
        def set(self):
            signal.set()
    worker(pipe, Gate(), url, messages, output_tokens, timeout, delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 6, 10])
    parser.add_argument("--seed", type=int, default=1937)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--long-rows", type=int, default=512)
    parser.add_argument("--deadline", type=float, default=300)
    parser.add_argument("--max-payload-gap", type=float, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(n < 1 or n > 10 for n in args.clients) or min(args.output_tokens,args.long_rows,args.deadline,args.max_payload_gap)<=0:
        parser.error("1–10 clients and positive sizes/deadlines required")
    if args.output.exists():
        parser.error("output already exists")
    report = {"scope": "seeded staggered text requests; coding tools, disk cache and restart recovery require separate qualification", "scenarios": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for count in args.clients:
        result = scenario(args.url.rstrip('/'), count, args.seed+count, args.output_tokens,
                          args.long_rows,args.deadline,args.max_payload_gap)
        report["scenarios"].append(result)
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        print(f"clients={count} passed={result['passed']} errors={result['errors']}", flush=True)
    return 0 if all(r["passed"] for r in report["scenarios"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
