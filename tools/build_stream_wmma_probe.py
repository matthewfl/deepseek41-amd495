#!/usr/bin/env python3
"""Compile the actual-kernel probe using a configured server's backend flags.

No executable is run. Requires compile_commands.json and built ggml shared libs.
"""
import argparse
import json
import pathlib
import shlex
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--build-dir', type=pathlib.Path, required=True)
p.add_argument('--output', type=pathlib.Path, default=pathlib.Path('/tmp/ds41-stream-wmma-probe'))
p.add_argument('--save-temps', action='store_true')
a = p.parse_args()
repo = pathlib.Path(__file__).resolve().parents[1]
build = a.build_dir.resolve()
entries = json.loads((build / 'compile_commands.json').read_text())
entry = next(e for e in entries if e['file'].endswith('/ggml-cuda/fattn.cu'))
original = pathlib.Path(entry['file']).parents[6]
args = shlex.split(entry['command'])
command = []
skip = False
for arg in args:
    if skip:
        skip = False
        continue
    if arg == '-o':
        skip = True
        continue
    if arg == '-c' or arg == entry['file']:
        continue
    command.append(arg.replace(str(original), str(repo)))
lib = build / 'runtime/deps/llama.cpp/ggml/src'
command += ['-UNDEBUG', '-ffunction-sections', '-fdata-sections',
            str(repo / 'tools/probe_stream_wmma.cu'), '-x', 'none',
            str(lib / 'ggml-hip/libggml-hip.so'), str(lib / 'libggml-base.so'),
            '-Wl,--gc-sections', '-Wl,-rpath,' + str(lib / 'ggml-hip'),
            '-Wl,-rpath,' + str(lib), '-o', str(a.output.resolve())]
if a.save_temps:
    command.append('-save-temps=obj')
print(shlex.join(command), flush=True)
subprocess.run(command, check=True, cwd=a.output.resolve().parent)
