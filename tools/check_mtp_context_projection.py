#!/usr/bin/env python3
"""Build and run the selected-weight projection diagnostic under the GPU flock."""
import argparse
import pathlib
import subprocess

p = argparse.ArgumentParser()
p.add_argument("model", type=pathlib.Path)
p.add_argument("capture", type=pathlib.Path)
p.add_argument("output", type=pathlib.Path)
p.add_argument("--build", type=pathlib.Path, required=True, help="Existing stable server build")
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
a.output.mkdir(parents=True, exist_ok=True)
lib = a.build.resolve() / "runtime/deps/llama.cpp/ggml/src"
cmd = ["g++", "-std=c++17", "-O2", str(root / "tests/runtime/screen_mtp_context_projection.cpp")]
for include in ["runtime/src/deepseek4", "third_party/nlohmann/include", "runtime/deps/llama.cpp/ggml/include", "runtime/deps/llama.cpp/ggml/src"]:
    cmd.append("-I" + str(root / include))
for directory in [lib, lib / "ggml-hip"]:
    cmd.extend(["-L" + str(directory), "-Wl,-rpath," + str(directory)])
cmd.extend(["-lggml", "-lggml-base", "-lggml-hip", "-o", str(a.output.resolve() / "screen")])
lock = ["flock", "/home/llm-server/.cache/ds41-gpu.lock"]
subprocess.run(lock + cmd, check=True)
with (a.output / "result.json").open("w") as result, (a.output / "run.log").open("w") as log:
    subprocess.run(lock + [str(a.output.resolve() / "screen"), str(a.model.resolve()), str(a.capture.resolve())], stdout=result, stderr=log, check=True)
