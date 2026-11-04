#!/usr/bin/env python3
"""Build private production objects and run bounded real-payload backend checks.
Never modifies installed libraries. Payloads come from scan_real_mxfp8_admission.py.
"""
import argparse
import fcntl
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('--build', type=Path, required=True)
p.add_argument('--payload-dir', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
build, out = a.build.resolve(), a.output.resolve()
out.mkdir(parents=True, exist_ok=True)
# Reuse configured production flags; rewrite only source/include and output paths.
for name in ('mmb', 'ggml-cuda'):
    target = f'runtime/deps/llama.cpp/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/{name}.cu.o'
    command = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands', target], text=True).splitlines()[-1]
    args = shlex.split(command)
    source = next(v for v in args if v.endswith('/ggml-cuda/' + name + '.cu'))
    configured_root = str(Path(source).parents[6])
    args = [v.replace(configured_root + '/runtime/', str(root / 'runtime') + '/') for v in args]
    for flag, suffix in (('-o', '.o'), ('-MF', '.d')):
        if flag in args:
            args[args.index(flag) + 1] = str(out / (name + suffix))
    with (out / (name + '-compile.log')).open('w') as log:
        subprocess.run(args, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)

ggml = root / 'runtime/deps/llama.cpp/ggml'
libs = [build / 'runtime/deps/llama.cpp/ggml/src/ggml-hip', build / 'runtime/deps/llama.cpp/ggml/src']
cmd = ['/opt/rocm/bin/hipcc', '-std=c++20', '-O2', '-UNDEBUG', '-DGGML_USE_HIP', '--offload-arch=gfx1151']
cmd += ['-I' + str(v) for v in (ggml / 'include', ggml / 'src', root / 'runtime/src')]
cmd += [str(root / 'tests/runtime/check_mxfp8_hilo_backend.cpp'), '-x', 'none', str(out / 'ggml-cuda.o'), str(out / 'mmb.o')]
cmd += ['-L' + str(v) for v in libs] + ['-Wl,-rpath,' + str(v) for v in libs]
cmd += ['-lggml-hip', '-lggml-base', '-lhipblas', '-lhipblaslt', '-lrocblas', '-o', str(out / 'check-backend')]
with (out / 'link.log').open('w') as log:
    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
lock = Path.home() / '.cache/ds41-gpu.lock'
lock.parent.mkdir(parents=True, exist_ok=True)
with lock.open('a') as lease:
    fcntl.flock(lease, fcntl.LOCK_EX)
    for name, role, k, m in (('attn_q_b', 1, 1280, 32768), ('attn_output_b', 2, 8192, 5120),
                             ('ffn_down_shexp', 3, 2304, 5120), ('engram_kv', 4, 6144, 25600)):
        for rows in range(8,13):
            result = subprocess.run([str(out / 'check-backend'), str(a.payload_dir.resolve() / (name + '.bin')),
                                 str(role), str(k), str(m), str(rows)], capture_output=True, text=True, timeout=20)
            (out / (name + f'-q{rows}.log')).write_text(result.stdout + result.stderr)
            print(result.stdout + result.stderr, flush=True)
            result.check_returncode()
