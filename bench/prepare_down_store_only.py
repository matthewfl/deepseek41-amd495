#!/usr/bin/env python3
"""Prepare exact production store-helper control; --build is CPU-only and requires coordination."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--build', action='store_true')
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
cuda = ROOT / 'runtime/deps/llama.cpp/ggml/src/ggml-cuda'
source = (cuda / 'mmb.cu').read_text()
start = source.index('template <bool DH_F16 = false, typename DRowFn>')
stop = source.index('// Canonical native E2M1', start)
helper = source[start:stop]
common = (cuda / 'qwen4exp-common.cuh').read_text()
begin = common.index('static __device__ __forceinline__ uint16_t q4x_f2bf')
end = common.index('// Depthwise-conv', begin)
unused_bf16 = common[begin:end]
q8 = (cuda / 'mmb-q8f16.cuh').read_text()
unused_half = re.search(r'__device__ __forceinline__ _Float16 mq_f2h_sat[^\n]+', q8).group()
harness = (ROOT / 'bench/down_store_only.inc').read_text()
text = ('#include <hip/hip_runtime.h>\n#include <cstdint>\n#include <cmath>\n'
        'typedef float v8f __attribute__((ext_vector_type(8)));\n' +
        unused_bf16 + unused_half + '\n' + helper + '\n' + harness)
path = out / 'down-store-only.cu'
path.write_text(text)
cmd = ['/opt/rocm/lib/llvm/bin/clang++', '-O3', '-std=c++17',
       '--offload-arch=gfx1151', '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip',
       str(path), '-L/opt/rocm/lib', '-lamdhip64',
       '-Wl,-rpath,/opt/rocm/lib', '-o', str(out / 'down-store-only')]
receipt = {'command': cmd, 'production_store_helper_sha256': hashlib.sha256(helper.encode()).hexdigest(),
           'production_mmb_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
           'generated_source_sha256': hashlib.sha256(text.encode()).hexdigest(),
           'harness_sha256': hashlib.sha256(harness.encode()).hexdigest(),
           'scope': 'store-only synthetic accumulators, exact actual roster IDs/descriptors; no weights/matrixbody, no production change',
           'gpu_launched': False}
(out / 'plan.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
if args.build:
    subprocess.run(cmd, check=True)
