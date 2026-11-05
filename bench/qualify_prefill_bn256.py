#!/usr/bin/env python3
"""Prepare by default; --run requires a separately authorized GPU-free window."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from gpu_lock import exclusive_gpu


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def bounded(command, *, timeout, **kwargs):
    # A timeout must terminate debugger/compiler children before releasing the lease.
    with subprocess.Popen(command, start_new_session=True, **kwargs) as process:
        try:
            result = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if result:
            raise subprocess.CalledProcessError(result, command)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen-root', type=Path, required=True)
    p.add_argument('--payload-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--abi-revision', default='74938da')
    p.add_argument('--run', action='store_true')
    a = p.parse_args()
    frozen, out = a.frozen_root.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = frozen / 'baseline/lib'
    candidate = frozen / 'variant/lib'
    # Both snapshots must carry exactly the same CPU/base/core GGML ABI.
    for stem in ('libggml', 'libggml-base', 'libggml-cpu'):
        x, y = baseline / (stem + '.so'), candidate / (stem + '.so')
        assert x.resolve().read_bytes() == y.resolve().read_bytes(), stem
    resources = json.loads((frozen / 'resources.json').read_text())
    assert len(resources) == 4
    assert all(r['group_segment_fixed_size'] <= 65536 and r['vgpr_count'] <= 256
               for r in resources)
    # Small spills are observations, deliberately NOT a qualification veto.
    ggml = 'runtime/deps/llama.cpp/ggml/'
    headers = {}
    public = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', a.abi_revision,
                                      '--', ggml + 'include'], cwd=ROOT, text=True).splitlines()
    names = [name[len(ggml):] for name in public if name.endswith('.h')]
    names.append('src/ggml-ds41-bulk.h')
    for name in names:
        data = subprocess.check_output(['git', 'show', a.abi_revision + ':' + ggml + name], cwd=ROOT)
        dst = out / 'headers' / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        headers[name] = hashlib.sha256(data).hexdigest()
    source = out / 'prefill_ffn_four_chunks.cpp'
    source.write_bytes((ROOT / 'bench/prefill_ffn_four_chunks.cpp').read_bytes())
    binary = out / 'benchmark'
    compile_command = [
        '/opt/rocm/bin/hipcc', '-O3', '-UNDEBUG', '-DGGML_USE_HIP',
        '-DDS41_PREFILL_MEMBER_ROWS=4096', '-DDS41_PREFILL_NATIVE_EXPERTS=48',
        '--offload-arch=gfx1151', '-std=c++20',
        '-I' + str(out / 'headers/include'), '-I' + str(out / 'headers/src'),
        '-I' + str(ROOT / ggml / 'src'), '-I' + str(ROOT / ggml / 'include'),
        str(source), '-L' + str(baseline), '-L' + str(baseline / 'ggml-hip'),
        '-Wl,-rpath,' + str(baseline), '-Wl,-rpath,' + str(baseline / 'ggml-hip'),
        '-lggml', '-lggml-base', '-lggml-hip', '-o', str(binary),
    ]
    gdb_command = ['gdb', '--return-child-result', '-q', '-batch',
                   '-ex', 'set auto-solib-add off', '-ex', 'set pagination off',
                   '-ex', 'run', '-ex', 'thread apply all bt 8', '--args', str(binary), '--run']
    plan = {'status': 'DEFERRED: resource concern; correctness and timing pending',
            'abi_revision': a.abi_revision, 'frozen_root': str(frozen),
            'headers': headers, 'resources': resources,
            'compile': compile_command, 'gdb': gdb_command,
            'event_repeats': 5, 'warmup_discard': 2, 'median_samples': 3,
            'source_sha256': digest(source), 'payload_dir': str(a.payload_dir.resolve())}
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    if not a.run:
        print('Prepared only; no compilation/GPU execution:', out / 'plan.json')
        return
    # Fail immediately if a live server holds the shared lease; never wait silently.
    with exclusive_gpu(inherit=True):
        with (out / 'compile.log').open('w') as log:
            bounded(compile_command, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        outputs, result = [], {}
        for label, library in (('baseline', baseline), ('candidate', candidate)):
            env = os.environ.copy()
            env['LD_LIBRARY_PATH'] = ':'.join((str(library), str(library / 'ggml-hip'), '/opt/rocm/lib'))
            env['DS41_FFN_NATIVE_DIR'] = str(a.payload_dir.resolve())
            env['DS41_FFN_EVENT_REPEATS'] = '5'
            env['DS41_FFN_OUTPUT_DUMP'] = str(out / (label + '-output.bin'))
            for name in ('LUCE_DS4_ROCTX', 'LUCE_DS41_PROFILE_DECODE_ONLY', 'DS41_FFN_CHECK_ONLY'):
                env.pop(name, None)
            log_path = out / (label + '-gdb.log')
            with log_path.open('w') as log:
                bounded(gdb_command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            text = log_path.read_text()
            assert 'exited normally' in text and 'Program received signal' not in text
            rows = [dict(re.findall(r'(\w+)=([^ ]+)', line)) for line in text.splitlines()
                    if line.startswith('RESULT ')]
            assert len(rows) == 3
            assert all(row['bitexact'] == '1' and float(row['NMSE']) == 0
                       and float(row['maxabs']) == 0 and float(row['replay_NMSE']) == 0
                       for row in rows)
            result[label] = rows
            outputs.append(out / (label + '-output.bin'))
        assert outputs[0].stat().st_size == 3 * 16384 * 5120 * 4
        with outputs[0].open('rb') as x, outputs[1].open('rb') as y:
            while True:
                a_chunk, b_chunk = x.read(8 << 20), y.read(8 << 20)
                assert a_chunk == b_chunk, 'Cross-library full output mismatch'
                if not a_chunk:
                    break
        result['bitwise_cross_library'] = True
        result['output_bytes'] = outputs[0].stat().st_size
        result['output_sha256'] = digest(outputs[0])
        result['baseline_binary_sha256'] = digest(baseline / 'ggml-hip/libggml-hip.so')
        result['candidate_binary_sha256'] = digest(candidate / 'ggml-hip/libggml-hip.so')
        result['status'] = 'Measured; no production integration authorized'
        (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
