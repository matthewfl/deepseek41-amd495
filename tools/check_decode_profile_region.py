#!/usr/bin/env python3
"""Model-free SDK selected-region proof; no serving or headline qualification."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import pathlib
import re
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--sdk', type=pathlib.Path, required=True)
p.add_argument('--build', type=pathlib.Path, required=True)
p.add_argument('--output', type=pathlib.Path, required=True)
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=False)
sdk = a.sdk.resolve()
lib = a.build.resolve() / 'runtime/deps/llama.cpp/ggml/src'
includes = ['-I'+str(root/x) for x in ['runtime/src', 'runtime/src/deepseek4', 'runtime/deps/llama.cpp/ggml/include', 'runtime/deps/llama.cpp/ggml/src']]
common = str(root/'runtime/src/deepseek4/deepseek4_roctx.cpp')
commands = []
def call(cmd, name, env=None, expected=0):
    commands.append(cmd)
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (a.output/name).write_text(result.stdout)
    if (expected == 0 and result.returncode != 0) or (expected != 0 and result.returncode == 0):
        raise RuntimeError(f'{name}: unexpected exit {result.returncode}: {result.stdout[-2000:]}')
    return result
with open('/home/llm-server/.cache/ds41-gpu.lock','w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    cpu = a.output/'cpu-test'
    call(['g++','-std=c++17','-O2',*includes,str(root/'tests/runtime/check_decode_profile_region.cpp'),common,'-o',str(cpu)], 'cpu-build.log')
    call([str(cpu)],'cpu-test.log')
    binary = a.output/'gpu-test'
    cmd = ['/opt/rocm/bin/hipcc','-std=c++17','-O2','--offload-arch=gfx1151','-DLUCE_BACKEND_HIP',*includes,str(root/'tests/runtime/check_decode_profile_region.hip.cpp'),common]
    for directory in [lib,lib/'ggml-hip']:
        cmd.extend(['-L'+str(directory),'-Wl,-rpath,'+str(directory)])
    cmd.extend(['-lggml-hip','-lggml-base','-ldl','-o',str(binary)])
    call(cmd,'gpu-build.log')
    env = dict(os.environ, OMP_NUM_THREADS='32')
    env.pop('LUCE_DS41_PROFILE_DECODE_ONLY',None)
    env.pop('LD_PRELOAD',None)
    call([str(binary)],'baseline.log',env)
    env['LUCE_DS41_PROFILE_DECODE_ONLY']='1'
    call([str(binary)],'missing-controls.log',env,expected=1)
    env['LD_LIBRARY_PATH']='/opt/rocm/lib'
    profiler = ['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--marker-trace','true','--selected-regions','true','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(a.output/'profile'),'--output-file','fixture','--',str(binary)]
    call(profiler,'selected.log',env)
traces = list((a.output/'profile').rglob('*kernel_trace.csv'))
assert len(traces)==1, traces
with traces[0].open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==1 and 'profile_selected' in rows[0]['Kernel_Name'], rows
record = {'scope':'model-free diagnostic','commands':commands,'kernel_trace':str(traces[0]),'recorded_kernels':[r['Kernel_Name'] for r in rows], 'prologue_and_epilogue_excluded':True,'missing_controls_rejected':True,'binary_sha256':hashlib.file_digest(binary.open('rb'),'sha256').hexdigest()}
record['private_env'] = {'LUCE_DS41_PROFILE_DECODE_ONLY': '1 (SDK run only)'}
record['paused_idle_samples'] = {}
for name in ['baseline', 'selected']:
    text = (a.output/(name+'.log')).read_text()
    match = re.search(r'paused_cpu_s=([0-9.]+) paused_wall_s=([0-9.]+)', text)
    assert match
    record['paused_idle_samples'][name] = {'process_cpu_s':float(match[1]), 'wall_s':float(match[2])}
(a.output/'proof.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
