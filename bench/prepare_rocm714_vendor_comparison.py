#!/usr/bin/env python3
"""Prepare a CPU-only, opt-in paired ROCm BLAS experiment. Never executes GPU code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = Path('/home/llm-server/.local/share/containers/storage/overlay/33371499aa9287ff294304d2c2402a25658acbee360f16e2df44ce41fcd06860/diff/usr/local/lib/python3.12/site-packages')
FROZEN = Path('/home/llm-server/.cache/ds41-runs/bf16-compute-roofline')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    binary = FROZEN / 'prefill-bf16-lt'
    core = OVERLAY / '_rocm_sdk_core'
    math = OVERLAY / '_rocm_sdk_libraries'
    for path in [binary, core / 'lib/libamdhip64.so.7', math / 'lib/librocblas.so.5',
                 math / 'lib/hipblaslt/library/gfx1151', math / '.kpack/blas_lib_gfx1151.kpack']:
        if not path.exists():
            raise RuntimeError(f'Missing preserved asset: {path}')
    # Separate processes, complete coherent runtime arms, same exact executable/converters.
    # No runtime/library installation or copying. The overlay must remain pinned.
    paths = {
        'opt724': [str(FROZEN), '/opt/rocm/lib'],
        'wheel714': [str(FROZEN), str(math / 'lib'), str(core / 'lib'),
                     str(core / 'lib/rocm_sysdeps/lib'), str(core / 'lib/llvm/lib')],
    }
    remove = ['LD_PRELOAD', 'HSA_TOOLS_LIB', 'ROCP_TOOL_LIB', 'ROCPROFILER_PRELOAD_LIBRARIES',
              'ROCBLAS_TENSILE_LIBPATH', 'HIPBLASLT_TENSILE_LIBPATH', 'ROCBLAS_USE_HIPBLASLT',
              'HIPBLASLT_TUNING_FILE', 'HIPBLASLT_LOG_MASK', 'ROCBLAS_LAYER', 'DS41_BF16_ROOFLINE']
    # Native math loader defaults locate kernel assets beside each real DSO. Do not
    # redirect 7.14 to the system's old Tensile database or vice versa.
    arms = {}
    for name, directories in paths.items():
        env = os.environ.copy()
        for key in remove:
            env.pop(key, None)
        env.update(LD_LIBRARY_PATH=':'.join(directories), OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1')
        # ldd -r performs ELF relocation only; no HIP/device initialization.
        audit = subprocess.run(['ldd', '-r', str(binary)], env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        (a.output / f'{name}-ldd.txt').write_text(audit.stdout)
        if 'not found' in audit.stdout or 'undefined symbol' in audit.stdout:
            raise RuntimeError(f'{name}: unresolved ABI; inspect ldd receipt')
        mapped = {}
        for line in audit.stdout.splitlines():
            if ' => /' in line:
                target = Path(line.split(' => ', 1)[1].split(' (', 1)[0])
                if any(k in target.name for k in ['hipblas', 'rocblas', 'amdhip', 'hsa-runtime', 'rocroller', 'roctx', 'comgr', 'kpack']):
                    mapped[str(target)] = sha(target)
        arms[name] = {'set_environment': {'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'],
                         'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
                      'unset_environment': remove, 'elf_resolution_sha256': mapped}
    # Layout-preserving representative projections, plus packed shared GU.
    cases = [('q_b', 2048), ('out_b', 2048), ('out_a', 2048), ('ffn_gu', 8192)]
    gdb_script = a.output / 'capture-maps.gdb'
    gdb_script.write_text('''set pagination off
set print thread-events off
set auto-solib-add off
set debuginfod enabled off
catch syscall exit_group
commands
silent
python
import gdb, os, pathlib
pid = gdb.selected_inferior().pid
pathlib.Path(os.environ['DS41_VENDOR_MAPS']).write_text(pathlib.Path('/proc/%d/maps' % pid).read_text())
end
continue
end
run
thread apply all bt 8
''')
    commands = []
    # Each process already alternates short rocBLAS/Lt timing order internally.
    # A B B A controls whole-runtime order as well, rather than comparing old seconds.
    for round_index, arm in enumerate(['opt724', 'wheel714', 'wheel714', 'opt724']):
        for role, rows in cases:
            stem = f'{round_index}-{arm}-{role}-{rows}'
            commands.append({'arm': arm, 'role': role, 'rows': rows,
                'environment_add': {'DS41_VENDOR_MAPS': str(a.output / (stem + '.maps'))},
                'argv': ['gdb', '--batch', '--return-child-result', '-x', str(gdb_script),
                         '--args', str(binary), role, str(rows)],
                'log': str(a.output / (stem + '.log')), 'timeout_seconds': 90})
    manifest = {'status': 'PREPARED ONLY; no build/GPU execution',
        'source_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'same_binary': {str(binary): sha(binary)},
        'same_converters': {str(FROZEN / n): sha(FROZEN / n) for n in ['libggml-hip.so.0', 'libggml-base.so.0']},
        'prepared_fixture_source': str(ROOT / 'bench/prefill_bf16_lt.cu'),
        'fixture_source_sha256': sha(ROOT / 'bench/prefill_bf16_lt.cu'),
        'wheel_metadata': {str(OVERLAY / n / 'METADATA'): sha(OVERLAY / n / 'METADATA') for n in [
            'rocm_sdk_libraries-7.14.0.dist-info', 'rocm_sdk_core-7.14.0.dist-info', 'rocm_sdk_device_gfx1151-7.14.0.dist-info']},
        'device_asset_record': {str(OVERLAY / 'rocm_sdk_device_gfx1151-7.14.0.dist-info/RECORD'):
                              sha(OVERLAY / 'rocm_sdk_device_gfx1151-7.14.0.dist-info/RECORD')},
        'arms': arms, 'commands_after_gpu_release_and_parent_review': commands,
        'required_external_lock': '/home/llm-server/.cache/ds41-gpu.lock',
        'precision': 'BF16 A/B and BF16 result, F32 accumulation; exact existing conversions',
        'timing': 'default complete-operation + GEMM timings, not ROOFLINE-only; full ABBA process arms',
        'gate': 'Every normal-exit RESULT must be finite, full_NMSE<=1e-6, each FP64_NMSE<=1e-4; '
                'these are predeclared screening thresholds, not previously enforced fixture gates. '
                'Reject unresolved/mixed runtime maps. No model quality or engine integration claim.',
        'limits': 'Complete-operation output-A still uses the frozen legacy F32 pack, not current direct-strided pack. '
                  'No full engine/native FP8-adapter, capture, admission or expert policy coverage. '
                  'Runtime+math arm changes together, so positive result needs a later coherent compatibility gate.'}
    (a.output / 'PLAN.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(a.output / 'PLAN.json')

if __name__ == '__main__':
    main()
