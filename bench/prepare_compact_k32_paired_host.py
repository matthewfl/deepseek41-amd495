#!/usr/bin/env python3
"""Reuse the qualified module-only GU oracle; compile a small host, no GPU."""
import argparse
import fcntl
import hashlib
import json
import pathlib
import re
import shutil
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--output', type=pathlib.Path, required=True)
ap.add_argument('--compile', action='store_true')
args = ap.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
cache = pathlib.Path.home() / '.cache/ds41-runs'
old = cache / 'iq2-routed-local-barrier-host-v2'
device = cache / 'compact-k32-paired-v1'
out = args.output.resolve()
out.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
origin = json.loads((old / 'plan.json').read_text())
assert sha(old / 'fixture.cpp') == origin['source_sha256']
query = (device / 'query.log').read_text()
assert re.findall(r'OCCUPANCY blocks(\d+)', query) == ['1', '2', '2']
assert 'PASS no_kernel_launch' in query
notes = (device / 'candidate-resource-notes.txt').read_text()
name = re.search(r'\.name:\s+([^\n]+)', notes)[1].strip()
assert '.private_segment_fixed_size: 0' in notes
h = (old / 'fixture.cpp').read_text().replace(str(old), str(out))
h = h.replace('hipModule_t ref_module,prod_module;', 'hipModule_t ref_module,prod_module,baseline_module;')
h = h.replace(' hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu;',
              ' CK(hipModuleLoad(&baseline_module,"' + str(out / 'baseline.hsaco') + '"));\n hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu;')
h = h.replace('hipModuleGetFunction(&cached_gu,prod_module,', 'hipModuleGetFunction(&cached_gu,baseline_module,')
oldname = origin['compile_gate']['candidate_name']
assert h.count(oldname) == 1
h = h.replace(oldname, name)
h = h.replace('sustained(0,3000,"warmup",-1);',
              'if(!std::getenv("DS41_K32_NUMERICAL_ONLY")){sustained(0,3000,"warmup",-1);')
h = h.replace('sustained(arm,1000,"timing",window++);', 'sustained(arm,1000,"timing",window++);}')
h = h.replace('baseline_and_candidate_same_module1', 'baseline_separate_c382_candidate_paired_K32_onebank1')
h = h.replace('local_barrier_selector', 'paired_K32_selector').replace('canonical/cached/localbarrier', 'canonical/cached/pairedK32')
# Retain all previous full-output/CPU-decode/FP64/immutability checks. Add guards
# without changing the 256-byte alignment or the arithmetic input bytes.
allocation = 'struct Allocation{void*p=nullptr;Allocation(size_t bytes){CK(hipMalloc(&p,bytes));}~Allocation(){hipFree(p);}};'
assert h.count(allocation) == 1
h = h.replace(allocation, '''struct Allocation{
 void*base=nullptr;void*p=nullptr;size_t bytes;
 Allocation(size_t n):bytes(n){CK(hipMalloc(&base,bytes+512));p=static_cast<char*>(base)+256;CK(hipMemset(base,0xa5,bytes+512));}
 ~Allocation(){uint8_t lo[256],hi[256];CK(hipMemcpy(lo,base,256,hipMemcpyDeviceToHost));CK(hipMemcpy(hi,static_cast<char*>(p)+bytes,256,hipMemcpyDeviceToHost));for(int i=0;i<256;++i)if(lo[i]!=0xa5||hi[i]!=0xa5)std::abort();CK(hipFree(base));}
};''')
(out / 'fixture.cpp').write_text(h)
base = cache / 'iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out'
assert sha(base) == 'c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
for name, source in [('reference.hsaco', old / 'reference.hsaco'),
                     ('production.hsaco', device / 'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out'),
                     ('baseline.hsaco', base)]:
    shutil.copyfile(source, out / name)
libs = cache / 'profile-128k-sizing-v1/lib'
assert sha(libs / 'libggml-hip.so.0') == '02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c'
for f in origin['DSO_hashes']:
    shutil.copyfile((libs / pathlib.Path(f).name).resolve(), out / pathlib.Path(f).name)
cmd = [x.replace(str(old), str(out)) for x in origin['host_compile']]
marker = '/runtime/deps/llama.cpp/ggml/'
cmd = ['-I' + str(root / ('runtime/deps/llama.cpp/ggml/' + x.split(marker, 1)[1]))
       if x.startswith('-I') and marker in x else x for x in cmd]
plan = {'source_origin': str(old / 'fixture.cpp'), 'origin_sha256': sha(old / 'fixture.cpp'),
        'source_sha256': sha(out / 'fixture.cpp'), 'command': cmd,
        'pins': {str(p): sha(p) for p in [out / 'fixture.cpp', out / 'reference.hsaco',
                 out / 'production.hsaco', out / 'baseline.hsaco',
                 *[out / pathlib.Path(f).name for f in origin['DSO_hashes']]]},
        'scope': 'Paired one-bank K32 GU only; unchanged current c382 baseline; no extra projection/intermediate',
        'numerical_gate': 'Both q128/q341 numerical-only before timing; inherited full F32/BF16 bit-exact checks,188743680CPU-decoded BF16words,32FP64spots unchanged; input/pointer/format immutability and new allocation guards.',
        'timing_gate': 'Same binary,3s warmup/arm,2ABBArounds>=1s/windows; >=1.25x completeGU in both cases and both round directions before wholeFFN consideration.',
        'GPU_execution': False}
(out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
print(out, flush=True)
if args.compile:
    with (pathlib.Path.home() / '.cache/ds41-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (out / 'build.log').open('w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        (out / 'build-result.json').write_text(json.dumps({'exit': result.returncode,
            'binary_sha256': sha(out / 'fixture') if result.returncode == 0 else None,
            'GPU_execution': False}, indent=2) + '\n')
        raise SystemExit(result.returncode)
