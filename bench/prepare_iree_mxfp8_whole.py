#!/usr/bin/env python3
"""Compile the fixed packed-MXFP8 whole-op fixture; never initialize a GPU."""
import argparse
import fcntl
import hashlib
import json
import pathlib
import re
import shlex
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--output', type=pathlib.Path, required=True)
args = ap.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
compiler = pathlib.Path.home() / '.cache/ds41-envs/iree/bin/iree-compile'
source = ROOT / 'bench/check_iree_mxfp8_whole.cpp'
mlir = ROOT / 'bench/iree_qb_mxfp8_explicit_extract.mlir'
libs = pathlib.Path.home() / '.cache/ds41-runs/profile-128k-sizing-v1/lib'
assert sha(libs / 'libggml-hip.so.0') == '02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c'
commands = []

def run(command, name):
    commands.append(command)
    (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    with (out / (name + '.log')).open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                       timeout=120, check=True)

with (pathlib.Path.home() / '.cache/ds41-gpu.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (out / 'host.cpp').write_bytes(source.read_bytes())
    (out / 'configured.mlir').write_bytes(mlir.read_bytes())
    common = ['--iree-hal-target-device=hip', '--iree-rocm-target=gfx1151',
              '--mlir-disable-threading']
    run([str(compiler), str(out / 'configured.mlir'),
         '--compile-from=executable-configurations', '--compile-to=executable-targets',
         '--iree-opt-level=O2', *common, '-o', str(out / 'target.mlir')], 'lower')
    text = (out / 'target.mlir').read_text()
    pattern = r'(?m)^([ \t]*)(%\d+) = rocdl.workgroup.id.x range <i32, 0, 4096> : i32$'
    matches = list(re.finditer(pattern, text))
    assert len(matches) == 1
    match = matches[0]
    indent, old = match.groups()
    replacement = '\n'.join(indent + line for line in [
        '%raster_raw = rocdl.workgroup.id.x range <i32, 0, 4096> : i32',
        '%raster_mask = llvm.mlir.constant(15 : i32) : i32',
        '%raster_shift8 = llvm.mlir.constant(8 : i32) : i32',
        '%raster_shift4 = llvm.mlir.constant(4 : i32) : i32',
        '%raster_low = llvm.and %raster_raw, %raster_mask : i32',
        '%raster_weights = llvm.shl %raster_low, %raster_shift8 : i32',
        '%raster_tokens = llvm.lshr %raster_raw, %raster_shift4 : i32',
        old + ' = llvm.or %raster_weights, %raster_tokens : i32'])
    text = text[:match.start()] + replacement + text[match.end():]
    assert sorted(((i & 15) << 8) | (i >> 4) for i in range(4096)) == list(range(4096))
    (out / 'mapped-target.mlir').write_text(text)
    run([str(compiler), str(out / 'mapped-target.mlir'),
         '--compile-from=executable-targets', '--compile-to=hal', *common,
         '--iree-hal-dump-executable-files-to=' + str(out / 'dump'),
         '-o', str(out / 'hal.mlir')], 'serialize')
    modules = list((out / 'dump').glob('*.hsaco'))
    assert len(modules) == 1
    module = modules[0]
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(module)], text=True)
    (out / 'resource-notes.txt').write_text(notes)
    for field in ['private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count']:
        assert int(re.search(r'\.' + field + r':\s+(\d+)', notes)[1]) == 0
    assert int(re.search(r'\.group_segment_fixed_size:\s+(\d+)', notes)[1]) == 18432
    assert int(re.search(r'\.vgpr_count:\s+(\d+)', notes)[1]) <= 256
    entry = next(x for x in json.loads((ROOT / 'build/server/compile_commands.json').read_text())
                 if x['file'].endswith('/mmb.cu'))
    defs = [x for x in shlex.split(entry['command']) if x.startswith('-D') and x != '-DNDEBUG']
    ggml = ROOT / 'runtime/deps/llama.cpp/ggml'
    includes = [ROOT / 'bench', ROOT / 'runtime/src', ROOT / 'runtime/hip_compat',
                ROOT / 'third_party/nlohmann/include', ggml / 'include', ggml / 'src',
                ggml / 'src/ggml-cuda']
    command = ['/opt/rocm/bin/hipcc', '--offload-arch=gfx1151', *defs, '-UNDEBUG',
               '-O2', '-std=c++17', str(out / 'host.cpp'),
               *['-I' + str(p) for p in includes], '-L' + str(libs),
               '-Wl,-rpath,' + str(libs), '-Wl,-l:libggml.so.0',
               '-Wl,-l:libggml-base.so.0', '-Wl,-l:libggml-hip.so.0',
               '-L/opt/rocm/lib', '-lhipblas', '-lamdhip64', '-o', str(out / 'host')]
    run(command, 'host-build')
    plan = {'command': command, 'module': str(module), 'module_sha256': sha(module),
            'source_sha256': sha(out / 'host.cpp'), 'GPU_execution': False,
            'scope': 'Fixed Q_B whole operator; original precision, packed264B layout and token-fast raster',
            'timing_gate': '>=1.20x complete current GGML graph, charging candidate input conversion',
            'pins': {str(p): sha(p) for p in [compiler, source, mlir, module, libs / 'libggml-hip.so.0']}}
    (out / 'build-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    (out / 'build-result.json').write_text(json.dumps({'exit': 0, 'host_sha256': sha(out / 'host'),
                                                     'GPU_execution': False}, indent=2) + '\n')
print(out)
