#!/usr/bin/env python3
"""Compile the private mapped-attention screen using a native build's HIP flags.

No model is loaded or reference library rebuilt. GPU execution obtains the
shared exclusive lock after compilation; output is component-only evidence.
"""
import argparse
import json
import pathlib
import shlex
import subprocess
from gpu_lock import exclusive_gpu

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference-build', type=pathlib.Path, required=True)
parser.add_argument('--output', type=pathlib.Path, required=True)
args = parser.parse_args()
repo = pathlib.Path(__file__).resolve().parents[1]
build = args.reference_build.resolve()
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=False)
entry = next(row for row in json.loads((build/'compile_commands.json').read_text())
             if row['file'].endswith('/ggml-cuda/fattn.cu'))
command = shlex.split(entry['command'])
command = command[:command.index('-o')]
command = ['-I'+str(repo/'runtime'/word.split('/runtime/', 1)[1])
           if word.startswith('-I') and '/runtime/' in word else word for word in command]
libs = build/'runtime/deps/llama.cpp/ggml/src'
binary = output/'screen'
command += ['-x', 'hip', str(repo/'tests/runtime/screen_independent_paged_attention.hip.cpp'),
            '-o', str(binary), '-L'+str(libs/'ggml-hip'), '-L'+str(libs),
            '-lggml-hip', '-lggml-base', '-L/opt/rocm/lib', '-lamdhip64',
            '-Wl,-rpath,'+str(libs/'ggml-hip')+':'+str(libs)]
(output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
with (output/'build.log').open('w') as log:
    subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
with exclusive_gpu():
    with (output/'screen.txt').open('w') as log:
        subprocess.run([str(binary)], stdout=log, stderr=subprocess.STDOUT, check=True)
print((output/'screen.txt').read_text())
