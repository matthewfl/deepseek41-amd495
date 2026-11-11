#!/usr/bin/env python3
"""Compile-only fixed one-bank paired K32 resource discriminator."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument('--output', type=pathlib.Path, required=True)
ap.add_argument('--compile', action='store_true')
args = ap.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
out = args.output.resolve()
out.mkdir(exist_ok=False)
source = root / 'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu'
header = root / 'bench/compact_gu_k32_paired.cuh'
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
(out / 'mmb.cu').write_bytes(source.read_bytes() + ('\n#include "' + str(header) + '"\n').encode())
# Every K32 tile covers each logical BF16 weight/input position exactly once.
weights = collections.Counter((t // 4 + i * 64, (t & 3) * 8 + j)
                              for t in range(256) for i in range(2) for j in range(8))
inputs = collections.Counter(((t + i * 256) // 4, ((t + i * 256) & 3) * 8 + j)
                             for t in range(256) for i in range(2) for j in range(8))
assert weights == inputs and len(weights) == 128 * 32 and set(weights.values()) == {1}
assert all((row * 40 + col) * 2 % 16 == 0
           for row in range(128) for col in range(0, 32, 8))
assert 8 * 256 * 4 <= 128 * 40 * 2  # Epilogue staging fits the B plane.
for ks in range(160):
    assert ks // 8 == (ks * 32) // 256 and (ks & 7) == ((ks * 32) % 256) // 32
assert [ks * 32 + kk for ks in range(160) for kk in [0, 16]] == list(range(0, 5120, 16))
proof = {'weight_positions_per_role': len(weights), 'unique_writers': True,
         'B_positions': len(inputs), '16byte_LDS_packet_alignment': True,
         'same_ascending_K16_sequence': True, 'stage_count': 160,
         'scale_refresh_every_K256': True, 'scale_slices_per_block': 8,
         'LDS_bytes': 3 * 128 * 40 * 2,
         'no_global_intermediate_or_extra_projection': True,
         'numerical_decoder_source': 'Identical cached-selector arithmetic and K32 mapping to qualified sequential control; GPU outputs remain untested.',
         'scope': 'Geometry/lifetime proof only; not emitted-resource, decode-word or GPU numerical qualification'}
(out / 'geometry-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
entry = next(x for x in json.loads((root / 'build/server/compile_commands.json').read_text())
             if x['file'].endswith('/mmb.cu'))
cmd = shlex.split(entry['command'])
cmd[cmd.index('-o') + 1] = str(out / 'mmb.o')
cmd[cmd.index(entry['file'])] = str(out / 'mmb.cu')
cmd += ['-I' + str(source.parent), '--save-temps=obj']
plan = {'scope': 'One paired K32 single-bank compile, no GPU discovery/execution',
        'command': cmd, 'cwd': str(out),
        'pins': {str(p): sha(p) for p in [source, header, out / 'mmb.cu', out / 'geometry-proof.json']},
        'resource_gate': '30720B LDS, block256/wave32; report natural VGPR/private/spills and inspect any spills before timing; require actual module API occupancy advantage >=2 versus current1.',
        'later_gate': 'Full exact F32/BF16/CPU decode/FP64/immutability before timing; >=1.25x complete paired GU at q128 andq341 before wholeFFN consideration.',
        'GPU_execution': False}
(out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
print(out, flush=True)
if args.compile:
    with (pathlib.Path.home() / '.cache/ds41-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        with (out / 'build.log').open('w') as log:
            result = subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=240, env=dict(os.environ, MAX_JOBS='32', CMAKE_BUILD_PARALLEL_LEVEL='32'))
        (out / 'build-result.json').write_text(json.dumps({'exit': result.returncode,
            'wall_seconds': time.monotonic() - t, 'GPU_execution': False}, indent=2) + '\n')
        assert all(sha(p) == h for p, h in plan['pins'].items())
        raise SystemExit(result.returncode)
