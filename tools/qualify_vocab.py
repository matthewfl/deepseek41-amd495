#!/usr/bin/env python3
"""Manually qualify native binary vocabulary lookup through the HTTP server.

Starts one exclusive-GPU server under gdb, exercises actual MTP/continuation,
full-logit sampling fallback and simultaneous greedy/sampled requests, then stops it. No autostart.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from benchmark import deadline
from gpu_lock import exclusive_gpu
from server import ROOT, ServerConfig


COUNTER = re.compile(r"\[ds41-vocab\] (binary|exact)_lanes=(\d+)")


def counters(text):
    result = {"binary": 0, "exact": 0}
    for name, value in COUNTER.findall(text):
        result[name] = int(value)
    return result


def counter_delta(before, after):
    return {key: after[key]-before[key] for key in ("binary", "exact")}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def get_json(url, timeout=2):
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


def native_child(debugger, binary):
    try:
        children = Path(f"/proc/{debugger}/task/{debugger}/children").read_text().split()
    except OSError:
        return None
    for child in children:
        try:
            if Path(f"/proc/{child}/exe").resolve() == binary:
                return int(child)
        except OSError:
            pass
    return None


def validate_response(response):
    if not response.get("id") or not response.get("choices"):
        raise ValueError("missing completion identity or choices")
    usage = response["usage"]
    if usage["completion_tokens"] < 1:
        raise ValueError("no output tokens generated")
    timings = usage["timings"]
    cached = int(timings.get("cached_prefix_tokens", 0))
    prefilled = int(timings.get("prefilled_tokens", 0))
    if cached+prefilled != usage["prompt_tokens"]:
        raise ValueError("cached and computed prompt accounting does not match")
    return usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"config/local.toml")
    parser.add_argument("--output", type=Path,
                        default=Path.home()/".cache/ds41-runs/vocab-integration")
    parser.add_argument("--port", type=int, default=8145)
    parser.add_argument("--startup-seconds", type=float, default=600)
    parser.add_argument("--seconds", type=float, default=600,
                        help="combined inference deadline after readiness, at most 600")
    args = parser.parse_args()
    if not 0 < args.seconds <= 600 or not 0 < args.startup_seconds <= 600:
        parser.error("startup and inference deadlines must be in (0,600]")
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"results.json").exists():
        parser.error("results.json already exists; select another --output to preserve it")
    binary = (ROOT/"build/server/ds41-server").resolve()
    config = replace(ServerConfig.read(args.config), host="127.0.0.1", port=args.port,
                     context=4096, chunk=4096, threads=32, concurrency=2,
                     mtp=True, vocab_lookup="binary")
    config = config.prepared(binary.parent/"ds41-checkpoint-converter")
    config.check_inputs(binary)
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex((config.host, config.port)) == 0:
            parser.error(f"port {config.port} is already occupied")
    env = config.environment(dict(os.environ))
    env.update(LUCE_DS41_VOCAB_AUDIT="1", LUCE_DS4_TIMING="1")
    command = ["gdb", "--batch", "--return-child-result",
        "-ex", "set pagination off", "-ex", "set auto-solib-add off",
        "-ex", "set debuginfod enabled off",
        "-ex", "handle SIGPIPE nostop noprint pass",
        "-ex", "handle SIGTERM nostop noprint pass",
        "-ex", "run", "-ex", "thread apply all bt", "--args"]+config.command(binary)
    libs = binary.parent/"runtime/deps/llama.cpp/ggml/src"
    hashed = [binary, libs/"libggml-base.so", libs/"libggml.so",
              libs/"ggml-hip/libggml-hip.so"]
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "short-context functional serving qualification; no 64K TPS claim",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,text=True),
        "configuration": {key:str(value) if isinstance(value,Path) else value
                          for key,value in vars(config).items()},
        "command": command,
        "controlled_environment": {key:value for key,value in env.items()
             if key.startswith(("LUCE_", "GGML_", "DS41_")) or key == "OMP_NUM_THREADS"},
        "sha256": {str(path.resolve()):sha256(path) for path in hashed},
        "requests": [], "passed": False,
    }
    (out/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    log_path = out/"gdb.log"
    url = f"http://{config.host}:{config.port}"
    process = None
    pid = None
    error = None

    def save():
        (out/"results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")

    def request(label, messages, *, tokens=16, temperature=0, penalty=1, expect_rejection=False):
        before_text = log_path.read_text(errors="replace")
        before = counters(before_text)
        body = {"model":"ds41", "messages":messages, "max_tokens":tokens,
                "temperature":temperature, "repetition_penalty":penalty,
                "reasoning_effort":"none", "stream":False}
        started = time.monotonic()
        started_ns = time.monotonic_ns()
        call = Request(url+"/v1/chat/completions", data=json.dumps(body).encode(),
                       headers={"Content-Type":"application/json"})
        try:
            with urlopen(call,timeout=max(.1, expires-time.monotonic())) as response:
                result = json.load(response)
        except HTTPError as exc:
            payload=exc.read(4096).decode(errors="replace")
            if not expect_rejection:
                raise RuntimeError(f"{label}: HTTP {exc.code}: {payload}") from exc
            result=json.loads(payload)
            detail=result.get("error",{})
            if exc.code != 500 or detail.get("code") != "admission_failed" or                "supports GPU-argmax sampling without penalties or constraints" not in detail.get("message", ""):
                raise ValueError(f"unexpected admission rejection: HTTP {exc.code}: {payload}") from exc
        else:
            if expect_rejection:
                raise ValueError("adaptive bulk unexpectedly accepted unsupported sampled request")
        after_text = log_path.read_text(errors="replace")
        entry = {"label":label, "body":body, "response":result,
                 "started_monotonic_ns":started_ns, "finished_monotonic_ns":time.monotonic_ns(),
                 "wall_s":time.monotonic()-started, "log_begin_chars":len(before_text),
                 "log_end_chars":len(after_text), "counters_before":before,
                 "counters_after":counters(after_text)}
        entry["counter_delta"] = counter_delta(before,entry["counters_after"])
        if expect_rejection:
            entry["expected_rejection"] = True
            entry["http_status"] = 500
        else:
            entry["usage"] = validate_response(result)
        return entry

    try:
        with exclusive_gpu(inherit=True) as gpu_lock, log_path.open("w") as log:
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,
                                       stderr=subprocess.STDOUT,pass_fds=(gpu_lock.fileno(),))
            try:
                ready_until = time.monotonic()+args.startup_seconds
                while time.monotonic() < ready_until:
                    if process.poll() is not None:
                        raise RuntimeError("server exited before readiness; inspect gdb.log")
                    pid = native_child(process.pid,binary) or pid
                    try:
                        metrics = get_json(url+"/metrics")
                        if metrics["readiness"]["ready"]:
                            break
                    except (OSError, ValueError, KeyError):
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("startup deadline expired")
                if not pid:
                    raise RuntimeError("native server PID not found under gdb")
                report["native_pid"] = pid
                report["ready_metrics"] = metrics
                text = log_path.read_text(errors="replace")
                report["startup_binary_reserve_present"] = "binary_vocab_reserved=83259392" in text
                report["startup_binary_pack_present"] = "mode=binary candidates=1024 packed_bytes=83256320" in text
                if not report["startup_binary_reserve_present"] or not report["startup_binary_pack_present"]:
                    raise ValueError("startup lacks nonzero binary admission/packing evidence")
                expires = time.monotonic()+args.seconds
                with deadline(args.seconds):
                    first_messages = [{"role":"user", "content":
                        "Explain in several sentences why asynchronous reads help an inference server. "
                        "Include examples of caching, memory pressure and cancellation."}]
                    first = request("greedy_mtp",first_messages)
                    report["requests"].append(first);save()
                    prefilled=first["usage"]["timings"].get("prefilled_tokens",0)
                    first["decode_binary_lower_bound"]=max(0,first["counter_delta"]["binary"]-prefilled)
                    if first["usage"].get("spec_decode_ran") is not True or first["decode_binary_lower_bound"] <= 0:
                        raise ValueError("greedy request did not exercise binary lookup beyond prompt prefill")
                    assistant = first["response"]["choices"][0]["message"].get("content", "")
                    continued = first_messages+[{"role":"assistant","content":assistant},
                        {"role":"user","content":"Continue that explanation with another concrete example."}]
                    second = request("continuation",continued)
                    report["requests"].append(second);save()
                    if second["usage"]["timings"].get("cached_prefix_tokens",0) <= 0:
                        raise ValueError("continued conversation did not reuse cached KV")
                    sampled = request("sampled_admission_rejection",[{"role":"user","content":
                        "Describe three practical uses of a priority queue in a server."}],
                        temperature=.7,penalty=1.1,expect_rejection=True)
                    report["requests"].append(sampled);save()
                    if sampled["counter_delta"] != {"binary":0,"exact":0}:
                        raise ValueError("rejected sampled request unexpectedly performed vocabulary inference")
                    again = request("greedy_after_sampling",[{"role":"user","content":
                        "Explain why a cache needs an eviction policy. Give several useful examples."}])
                    report["requests"].append(again);save()
                    if again["counter_delta"]["binary"] <= 0:
                        raise ValueError("binary lookup did not resume after sampled rejection")
                    pair_messages = [
                        [{"role":"user","content":"Explain one benefit of sequential memory access."}],
                        [{"role":"user","content":"Explain one benefit of explicit memory ownership."}]]
                    with ThreadPoolExecutor(max_workers=2) as workers:
                        futures = [workers.submit(request,f"concurrent_{i+1}",messages,tokens=8,
                                                  temperature=0)
                                   for i,messages in enumerate(pair_messages)]
                        for future in futures:
                            report["requests"].append(future.result());save()
                    report["concurrent_counter_note"] = "Concurrent log intervals overlap; their per-request deltas are not additive."
                    report["final_metrics"] = get_json(url+"/metrics")
                    report["final_counters"] = counters(log_path.read_text(errors="replace"))
                    report["passed"] = True
            finally:
                pid = pid or native_child(process.pid,binary)
                if pid and process.poll() is None:
                    os.kill(pid,signal.SIGTERM)
                try:
                    report["gdb_exit"] = process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    report["shutdown_forced"] = True
                    if pid:
                        try: os.kill(pid,signal.SIGKILL)
                        except ProcessLookupError: pass
                    process.kill();report["gdb_exit"] = process.wait(timeout=30)
                if report["gdb_exit"] != 0 or report.get("shutdown_forced"):
                    report["passed"] = False
                    raise RuntimeError("server did not shut down cleanly; inspect gdb.log")
    except Exception as exc:
        error = exc
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps({"passed":report["passed"], "results":str(out/"results.json"),
                      "requests":len(report["requests"]), "error":report.get("error")}))
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
