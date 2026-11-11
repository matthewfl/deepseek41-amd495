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
ap.add_argument('--packed-words', action='store_true', help='Explicit aligned 64-bit header/code loads')
ap.add_argument('--att-host', action='store_true', help='Also compile the fixed-ordinal ATT host')
args = ap.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
compiler = pathlib.Path.home() / '.cache/ds41-envs/iree/bin/iree-compile'
source = ROOT / 'bench/check_iree_mxfp8_whole.cpp'
mlir = ROOT / ('bench/iree_qb_mxfp8_explicit_words.mlir' if args.packed_words else
               'bench/iree_qb_mxfp8_explicit_extract.mlir')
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
    if args.packed_words:
        # Make the fixed lane vector explicit for the address proof. This fold
        # alone did not fix conservative gather lowering in the measured gate.
        step = r'(?m)^([ \t]*)(%\d+) = llvm.intr.stepvector : vector<8xi64>$'
        steps = list(re.finditer(step, text))
        assert len(steps) == 1
        match = steps[0]
        replacement = (match[1] + match[2] +
                       ' = llvm.mlir.constant(dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi64>) : vector<8xi64>')
        text = text[:match.start()] + replacement + text[match.end():]
        # This fixed geometry gives each thread eight consecutive K values,
        # starting at a multiple of eight. Both the code word and scale-header
        # word are identical across that vector. Prove the complete within-tile
        # mapping and extreme row tiles; intermediate tiles add an 8-aligned
        # constant. Do not generalize this rewrite to arbitrary gathers.
        packets = 0
        for tile in [0, 255]:
            for tid in range(128):
                for stage in range(40):
                    for row_part in range(4):
                        row = tile * 128 + (tid >> 2) + 32 * row_part
                        ks = [stage * 32 + (tid & 3) * 8 + lane for lane in range(8)]
                        codes = [row * 1320 + (k // 256) * 264 + 8 + k % 256 for k in ks]
                        scales = [row * 1320 + (k // 256) * 264 + (k % 256) // 32 for k in ks]
                        assert len({a // 8 for a in codes}) == len({a // 8 for a in scales}) == 1
                        assert min(codes + scales) >= 0 and max(codes + scales) < 43253760
                        packets += 1
        assert all((tile * 128 * 1320) % 8 == 0 for tile in range(256))
        masks = re.findall(r'(%\d+) = llvm.mlir.constant\(dense<true> : vector<8xi1>\)', text)
        assert len(masks) == 1
        gather = (r'(?m)^([ \t]*)(%\d+) = llvm.intr.masked.gather\((%\d+), ' + masks[0] +
                  r', (%\d+)\), alignment\(8\) : \(vector<8x!llvm.ptr<7>>, vector<8xi1>, vector<8xi64>\) -> vector<8xi64>$')
        gathers = list(re.finditer(gather, text))
        assert len(gathers) == 16
        def broadcast_word(m):
            indent, result, pointers, poison = m.groups()
            prefix = '%uniform' + result[1:]
            return '\n'.join(indent + line for line in [
                prefix + '_zero = llvm.mlir.constant(0 : i32) : i32',
                prefix + '_ptr = llvm.extractelement ' + pointers + '[' + prefix + '_zero : i32] : vector<8x!llvm.ptr<7>>',
                prefix + '_word = llvm.load ' + prefix + '_ptr <alignment = 8> : !llvm.ptr<7> -> i64',
                prefix + '_insert = llvm.insertelement ' + prefix + '_word, ' + poison + '[' + prefix + '_zero : i32] : vector<8xi64>',
                result + ' = llvm.shufflevector ' + prefix + '_insert, ' + poison + ' [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xi64>'])
        text = re.sub(gather, broadcast_word, text)
        (out / 'uniform-word-proof.json').write_text(json.dumps({
            'scope': 'Only frozen 128x128/K32/128-thread Q_B packed-word decoder',
            'extreme_row_tiles': [0, 255], 'packets_checked': packets,
            'all_intermediate_row_tile_offsets_8_aligned': True,
            'K_per_thread_vector': 8, 'all_masks_true': True,
            'gathers_replaced': len(gathers), 'source_bytes': 43253760,
            'same_pointer_each_lane': True, 'GPU_execution': False}, indent=2) + '\n')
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
    if args.packed_words:
        assembly = next((out / 'dump').glob('*.rocmasm')).read_text()
        loads = re.findall(r'(?m)^\s*(?:buffer_load|global_load|flat_load)\w*', assembly)
        # Byte-gather baseline has 108 static global loads. Require a substantial
        # actual lowering change before building/running another host fixture.
        assert len(loads) <= 54, ('packed-load lowering gate failed', len(loads))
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
    if args.att_host:
        att = out / 'att-build'
        att.mkdir()
        (att / 'att-host.cpp').write_bytes(source.read_bytes())
        att_command = command.copy()
        att_command[att_command.index(str(out / 'host.cpp'))] = str(att / 'att-host.cpp')
        att_command.insert(1, '-DDS41_CAPTURE_ATT')
        att_command[-1] = str(att / 'att-host')
        run(att_command, 'att-host-build')
    plan = {'command': command, 'module': str(module), 'module_sha256': sha(module),
            'source_sha256': sha(out / 'host.cpp'), 'GPU_execution': False,
            'scope': 'Fixed Q_B whole operator; original precision, packed264B layout and token-fast raster',
            'timing_gate': '>=1.20x complete current GGML graph, charging candidate input conversion',
            'pins': {str(p): sha(p) for p in [compiler, source, mlir, module, libs / 'libggml-hip.so.0']}}
    (out / 'build-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    (out / 'build-result.json').write_text(json.dumps({'exit': 0, 'host_sha256': sha(out / 'host'),
                                                     'GPU_execution': False}, indent=2) + '\n')
print(out)
