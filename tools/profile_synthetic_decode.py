#!/usr/bin/env python3
"""Real-weight, zero-KV kernel diagnostic; never serving-throughput evidence."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import os
import re
import statistics
import subprocess

from gpu_lock import exclusive_gpu
from server import ROOT, ServerConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--binary', type=Path, default=ROOT/'build/server/ds41-bench-synthetic-decode')
    parser.add_argument('--model', type=Path, help='existing prepared target; no checkpoint preparation is performed')
    parser.add_argument('--sdk', type=Path, help='rocprof SDK root; measured rounds only')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--position', type=int, default=131072)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=8)
    args = parser.parse_args()
    try:
        config = ServerConfig.read(args.config)
        if config.mtp or config.concurrency != 4 or config.context != 401408 or config.indexer_lookup != 'exact' or config.chunk != 2048:
            raise ValueError('requires the 401408-capacity, four-stream, chunk2048, exact-indexer AR profile')
        if args.model:
            config = replace(config, prepared_model=args.model.resolve())
        if config.prepared_model is None:
            raise ValueError('supply --model with the completed prepared target')
        if not 65536 <= args.position < config.context or not 4 <= args.warmup <= 32 or not 1 <= args.rounds <= 32:
            raise ValueError('position must be >=65536; warmup 4..32 and rounds 1..32')
        if args.position + args.warmup + args.rounds > config.context:
            raise ValueError('seed and diagnostic rounds exceed configured capacity')
        binary = args.binary.resolve()
        config.check_inputs(binary)
        # SDK selected regions collect kernels without installing per-node
        # diagnostic callbacks. Those callbacks deliberately disable replay.
        env = config.environment(dict(os.environ), profile=False)
        fast = ('LUCE_DS41_PAGED_MAP_BUCKETS', 'LUCE_DS41_SHARE_PAGED_MAP_INPUTS',
                'LUCE_DS41_INDEXER_DIRECT_PAGED_B', 'GGML_CUDA_EAGER_REPLAY')
        if any(env.get(key) != '1' for key in fast):
            raise ValueError('maintained four-stream target execution flags are missing; update the launcher policy')
        command = [str(binary), str(config.prepared_model), str(config.context),
                   str(args.position), str(args.warmup), str(args.rounds)]
        output = args.output.resolve()
        if args.sdk:
            sdk = args.sdk.resolve()
            if not (sdk/'bin/rocprofv3').is_file():
                raise ValueError('missing sdk/bin/rocprofv3')
            env['LD_LIBRARY_PATH'] = '/opt/rocm/lib'
            env['LUCE_DS41_PROFILE_DECODE_ONLY'] = '1'
            command = ['/usr/bin/python3', str(sdk/'bin/rocprofv3'), '--rocm-root', str(sdk),
                       '--kernel-trace', '--hip-trace', '--marker-trace', 'true', '--selected-regions', 'true',
                       '--selected-regions-ref-count', 'true',
                       '--disable-signal-handlers', 'true', '--output-format', 'csv',
                       '--output-directory', str(output/'profile'), '--output-file', 'synthetic-kv',
                       '--'] + command
        command = ['gdb', '--batch', '--return-child-result',
                   '-ex', 'set pagination off', '-ex', 'set auto-solib-add off',
                   '-ex', 'set debuginfod enabled off',
                   '-ex', 'handle SIGPIPE nostop noprint pass',
                   '-ex', 'handle SIGTERM nostop noprint pass',
                   '-ex', 'run', '-ex', 'sharedlibrary', '-ex', 'thread apply all bt', '--args'] + command
        # The parent retains the lock for the entire SDK/application lifetime.
        with exclusive_gpu():
            output.mkdir(parents=True, exist_ok=False)
            manifest = {'scope': 'real weights with synthetic zero KV; kernel diagnostic only',
                        'serving_tps_qualification': False, 'prompt_prefill': False,
                        'capacity': config.context, 'slots': 4, 'seed_position': args.position,
                        'warmup_rounds': args.warmup, 'measured_rounds': args.rounds,
                        'command': command, 'environment': {key: value for key, value in env.items()
                            if key.startswith(('LUCE_', 'GGML_', 'DS41_'))}}
            (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            with (output/'diagnostic.log').open('w') as log:
                result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            manifest['returncode'] = result.returncode
            (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            if result.returncode == 0:
                rounds = [dict(re.findall(r'(\w+)=([^ ]+)', line))
                          for line in (output/'diagnostic.log').read_text().splitlines()
                          if line.startswith('synthetic_kv_round phase=measured')]
                if len(rounds) != args.rounds:
                    raise ValueError('diagnostic exited without the requested measured-round records')
                summary = {'scope': manifest['scope'], 'measured_rounds': len(rounds),
                           'mean_wall_ms': statistics.mean(float(row['wall_ms']) for row in rounds),
                           'mean_compute_ms': statistics.mean(int(row['compute_us'])/1000 for row in rounds),
                           'captures': int(rounds[-1]['captures']), 'replays': int(rounds[-1]['replays']),
                           'fallbacks': int(rounds[-1]['fallbacks']),
                           'last_fallback': rounds[-1]['last_fallback']}
                (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
                print(json.dumps(summary, indent=2))
            return result.returncode
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f'synthetic decode: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
