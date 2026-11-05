#!/usr/bin/env python3
"""Private standalone library screen; build-only unless --run is explicit."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--build', required=True, type=Path)
p.add_argument('--output', required=True, type=Path)
p.add_argument('--run', action='store_true')
p.add_argument('--role', choices=('q_b', 'out_b', 'out_a', 'square', 'ffn_gu', 'ffn_down'), default='q_b')
p.add_argument('--rows', type=int, choices=(256, 512, 2048, 4096, 8192), default=512)
a = p.parse_args()
build, out = a.build.resolve(), a.output.resolve()
out.mkdir(parents=True, exist_ok=True)
entries = json.loads((build / 'compile_commands.json').read_text())
e = next(e for e in entries if e['file'].endswith('/check_admitted_arena.cu'))
args = shlex.split(e['command'])
args = ['-O1' if v == '-O3' else v for v in args]
args[args.index('-o') + 1] = str(out / 'bench.o')
args[-1] = str(root / 'bench/prefill_bf16_lt.cu')
with (out / 'build.log').open('w') as log:
    subprocess.run(args, cwd=e['directory'], stdout=log, stderr=subprocess.STDOUT,
                   check=True, timeout=90)
    # Snapshot only shared libraries needed by this diagnostic. Production
    # libraries and serving commands are never rewritten.
    libdir = build / 'runtime/deps/llama.cpp/ggml/src'
    libs = [libdir / 'ggml-hip/libggml-hip.so.0', libdir / 'libggml-base.so.0']
    receipt = {}
    for source in libs:
        dest = out / source.name
        shutil.copyfile(source.resolve(), dest)
        receipt[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    link = [args[0], '--offload-arch=gfx1151', str(out / 'bench.o'),
            '-o', str(out / 'prefill-bf16-lt'), '-L' + str(out),
            '-l:libggml-hip.so.0', '-l:libggml-base.so.0', '-L/opt/rocm/lib',
            '-lhipblas', '-lhipblaslt', '-lamdhip64',
            '-Wl,-rpath,' + str(out) + ':/opt/rocm/lib']
    subprocess.run(link, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
(out / 'manifest.json').write_text(json.dumps({
    'scope': 'random MXFP8 weights, actual production conversions, BF16/F32acc/BF16 semantics',
    'production_dispatch_changed': False, 'gpu_run_requested': a.run,
    'source_sha256': hashlib.sha256((root / 'bench/prefill_bf16_lt.cu').read_bytes()).hexdigest(),
    'library_sha256': receipt, 'role': a.role, 'rows': a.rows,
    'build_command': args, 'link_command': link}, indent=2) + '\n')
if a.run:
    lock = Path(os.environ.get('DS41_GPU_LOCK', Path.home() / '.cache/ds41-gpu.lock'))
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, LD_LIBRARY_PATH=str(out) + ':/opt/rocm/lib')
        with (out / f'{a.role}-{a.rows}.log').open('w') as log:
            subprocess.run([str(out / 'prefill-bf16-lt'), a.role, str(a.rows)],
                           env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=90)
