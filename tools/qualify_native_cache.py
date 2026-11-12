#!/usr/bin/env python3
"""Seed independent native conversations, then qualify their disk continuations.

Run seed against an idle server, restart it, then run restore against the same
cache directory. Numerical inference is real; neither phase manipulates cache
files or calls an administrative eviction shortcut. Artifacts retain messages
and generated text so the restarted request extends the actual conversation.
Shared-prefix seeds a fresh system head, then runs two different questions
concurrently, requiring RAM prefix reuse without substituting disk copies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import threading
import uuid
from urllib.request import urlopen

from benchmark import deadline, fit_prompt, post, read_stream


def get(url, path, timeout):
    with urlopen(url + path, timeout=timeout) as response:
        return json.load(response)


def generate(url, messages, output_tokens, timeout):
    body = {"model": "ds41", "messages": messages, "max_tokens": output_tokens,
            "temperature": 0, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
    started = time.monotonic()
    with post(url + "/v1/chat/completions", body, timeout) as response:
        result = read_stream(response, started)
    if not result["generated_text"]:
        raise RuntimeError("no visible answer to extend")
    result["request_messages"] = messages
    return result


def assess_restores(results, before, after, minimum_cached):
    errors = []
    for index, result in enumerate(results):
        usage = result.get("usage", {})
        cached = usage.get("timings", {}).get("cached_prefix_tokens", 0)
        if cached < minimum_cached:
            errors.append(f"conversation {index}: only {cached} cached tokens")
    if not before.get("enabled") or not after.get("enabled"):
        errors.append("disk-cache metrics do not confirm enabled persistence")
    if after.get("loads", 0) - before.get("loads", 0) < len(results):
        errors.append("not every continuation has a measured disk-cache load")
    if after.get("load_failures", 0) != before.get("load_failures", 0):
        errors.append("a native disk frame failed validation")
    if after.get("backpressure_waits", 0):
        errors.append("disk writer blocked enqueue")
    return errors


def assess_shared_prefix(results, before, after, peak_active):
    errors=[]
    if len(results)!=3:
        return ["shared-prefix phase requires one seed and two independent requests"]
    cached=[]
    for result in results[1:]:
        reused=result.get("usage",{}).get("timings",{}).get("cached_prefix_tokens",0)
        limit=min(results[0].get("usage",{}).get("prompt_tokens",0),
                  result.get("usage",{}).get("prompt_tokens",0))
        if reused<512 or reused>=limit:
            errors.append(f"invalid shared head length: {reused}")
        cached.append(reused)
    if cached[0]!=cached[1]:
        errors.append("independent requests restored different heads")
    if type(before.get("loads")) is not int or type(after.get("loads")) is not int or after["loads"]!=before["loads"]:
        errors.append("RAM page-sharing phase must not substitute independent disk copies")
    if peak_active<2:
        errors.append("independent prefix users were not observed active together")
    return errors


def shared_prefix_phase(url, output_tokens, timeout, report):
    # The nonce precedes the shared head, preventing reuse of a prior disk
    # snapshot. This phase must exercise RAM page sharing, not separate imports.
    system=(f"Shared head qualification {uuid.uuid4().hex}. "
            "You are a practical engineering assistant. Answer in two sentences.\n"+
            "\n".join(f"Engineering note {i}: preserve ownership, validate inputs, bound resource use and record useful measurements."
                       for i in range(128)))
    questions=["Explain how a circular buffer handles capacity.",
               "Explain why immutable data helps concurrency.",
               "Explain why a database uses transactions."]
    def messages(question):
        return [{"role":"system","content":system},{"role":"user","content":question}]
    before=get(url,"/metrics",timeout).get("disk_prefix_cache",{})
    report["results"].append(generate(url,messages(questions[0]),output_tokens,timeout))
    gate=threading.Barrier(2)
    def request(question):
        gate.wait(timeout=min(timeout,30))
        return generate(url,messages(question),output_tokens,timeout)
    peak=0
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures=[workers.submit(request,question) for question in questions[1:]]
        while any(not future.done() for future in futures):
            metrics=get(url,"/metrics",timeout)
            peak=max(peak,metrics.get("server",{}).get("active_requests",0))
            time.sleep(.02)
        report["results"].extend(future.result() for future in futures)
    after=get(url,"/metrics",timeout).get("disk_prefix_cache",{})
    report.update(before=before,after=after,peak_active_requests=peak)
    report["errors"]=assess_shared_prefix(report["results"],before,after,peak)
    report["passed"]=not report["errors"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed", "restore", "shared-prefix"))
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--seed-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--deadline", type=float, default=600)
    args = parser.parse_args()
    if not 1 <= args.clients <= 10 or args.context_tokens < 512 or args.output_tokens < 2 or args.deadline <= 0:
        parser.error("1–10 clients, >=512 context tokens, >=2 output tokens and positive deadline required")
    if args.phase in ("seed","restore") and args.seed_report is None:
        parser.error("seed and restore require --seed-report")
    if args.output.exists() or (args.phase == "seed" and args.seed_report.exists()):
        parser.error("refusing to replace existing evidence")
    url = args.url.rstrip("/")
    report = {"phase": args.phase, "results": [], "errors": [], "passed": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with deadline(args.deadline):
            if args.phase == "seed":
                for index in range(args.clients):
                    source = (f"Independent cache qualification conversation {index}.\n"
                              "Read the notes below and give a short plain English summary.\n" +
                              "\n".join(f"Component {index}-{row}: validate inputs, preserve ownership and test error recovery."
                                        for row in range(200)))
                    prompt, _ = fit_prompt(url, args.context_tokens, source, args.deadline)
                    result = generate(url, [{"role": "user", "content": prompt}], args.output_tokens, args.deadline)
                    report["results"].append(result)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    print(f"seed {index}: prompt={result['usage']['prompt_tokens']} wall={result['wall_s']:.2f}s", flush=True)
                report["passed"] = True
                args.seed_report.parent.mkdir(parents=True, exist_ok=True)
                args.seed_report.write_text(json.dumps(report, indent=2) + "\n")
            elif args.phase=="shared-prefix":
                shared_prefix_phase(url,args.output_tokens,args.deadline,report)
            else:
                seeded = json.loads(args.seed_report.read_text())
                if not seeded.get("passed") or len(seeded["results"]) < args.clients:
                    raise ValueError("seed phase incomplete")
                # Earliest, middle and newest conversations exercise old spills
                # and shutdown snapshots. Four active slots process the burst.
                indices = sorted({0, args.clients // 2, args.clients - 1})
                before = get(url, "/metrics", args.deadline).get("disk_prefix_cache", {})
                messages = [seeded["results"][i]["request_messages"] + [
                    {"role": "assistant", "content": seeded["results"][i]["generated_text"]},
                    {"role": "user", "content": "Continue with one concrete example."}] for i in indices]
                with ThreadPoolExecutor(max_workers=4) as workers:
                    report["results"] = list(workers.map(
                        lambda item: generate(url, item, args.output_tokens, args.deadline), messages))
                after = get(url, "/metrics", args.deadline).get("disk_prefix_cache", {})
                report.update(before=before, after=after, seed_indices=indices)
                report["errors"] = assess_restores(report["results"], before, after, 512)
                report["passed"] = not report["errors"]
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report["errors"].append(str(error))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "errors": report["errors"]}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
