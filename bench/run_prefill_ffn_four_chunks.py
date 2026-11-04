#!/usr/bin/env python3
"""Current-operator prefill comparison; GPU execution requires --run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from gpu_lock import exclusive_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lib-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--member-rows', type=int, choices=(512, 1024, 2048, 4096), default=512)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--extra-native-gu', action='store_true', help='Explicit diagnostic split-nativeGU intermediate scratch')
    parser.add_argument('--native-experts',type=int,default=0)
    parser.add_argument('--native-payload-dir',type=Path)
    parser.add_argument('--output-dump',type=Path)
    parser.add_argument('--sdk', type=Path, help='Selected-region SDK profile; diagnostic timings')
    args = parser.parse_args()
    if not 0<=args.native_experts<=384 or (args.native_experts and not args.native_payload_dir):
        parser.error('native experts require0..384 and an actual payload directory')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    library = args.lib_dir.resolve()
    hip = library / 'ggml-hip'
    binary = output / 'prefill-ffn-four-chunks'
    compile_command = [
        'hipcc', '-O3', '-UNDEBUG', '-DGGML_USE_HIP',
        f'-DDS41_PREFILL_MEMBER_ROWS={args.member_rows}',
        f'-DDS41_PREFILL_NATIVE_EXPERTS={args.native_experts}',
        '--offload-arch=gfx1151', '-std=c++20',
        '-Iruntime/deps/llama.cpp/ggml/src',
        '-Iruntime/deps/llama.cpp/ggml/include',
        'bench/prefill_ffn_four_chunks.cpp',
        '-L' + str(library), '-L' + str(hip),
        '-Wl,-rpath,' + str(library), '-Wl,-rpath,' + str(hip),
        '-lggml', '-lggml-base', '-lggml-hip', '-o', str(binary),
    ]
    if args.extra_native_gu:
        compile_command.insert(1, '-DDS41_PREFILL_EXTRA_NATIVE_GU=1')
    # CPU compilation also competes for package power and bandwidth with GPU
    # timing. Hold the same lease over compilation and optional execution.
    with exclusive_gpu(inherit=True):
        subprocess.run(compile_command, cwd=ROOT, check=True)
        if not args.run:
            print('Compiled only:', binary)
            return
        environment = os.environ.copy()
        environment['LD_LIBRARY_PATH'] = ':'.join((str(library), str(hip), '/opt/rocm/lib',
                                                   environment.get('LD_LIBRARY_PATH', '')))
        if args.native_payload_dir: environment['DS41_FFN_NATIVE_DIR']=str(args.native_payload_dir.resolve())
        if args.output_dump: environment['DS41_FFN_OUTPUT_DUMP']=str(args.output_dump.resolve())
        command = [str(binary), '--run']
        if args.sdk:
            sdk = args.sdk.resolve()
            command = [
                '/usr/bin/python3', str(sdk / 'bin/rocprofv3'), '--rocm-root', str(sdk),
                '--kernel-trace', '--marker-trace', 'true', '--selected-regions', 'true',
                '--selected-regions-ref-count', 'true', '--disable-signal-handlers', 'true',
                '--output-format', 'csv', '--output-directory', str(output / 'profile'),
                '--output-file', 'prefill-ffn', '--', *command, '--profile',
            ]
            environment.pop('LUCE_DS4_ROCTX', None)
            environment.pop('LUCE_DS41_PROFILE_DECODE_ONLY', None)
        with (output / 'results.log').open('w') as log:
            subprocess.run(['timeout', '180s', *command], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True, env=environment)
        print((output / 'results.log').read_text())


if __name__ == '__main__':
    main()
