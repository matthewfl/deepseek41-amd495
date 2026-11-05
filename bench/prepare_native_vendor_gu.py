#!/usr/bin/env python3
"""Private native BF16-output vendor GU control; prepare only unless --run."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--build', type=Path, default=Path('/home/llm-server/ds41-adaptive-runtime/build/server'))
p.add_argument('--output', type=Path, required=True)
p.add_argument('--payloads', type=Path, default=Path.home()/'.cache/ds41-runs/prefill-native-big-payloads')
p.add_argument('--run', action='store_true')
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=True)
if (out/'plan.json').exists():
    raise SystemExit('Refuse to overwrite prior artifact plan; use a new output directory')
build = a.build.resolve()
entry = next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'))
original = Path(entry['file'])
harness = root/'bench/native_vendor_gu_control.inc'
source = out/'native-vendor-gu.cu'
source.write_text(original.read_text()+'\n#include "'+str(harness)+'"\n')
command = shlex.split(entry['command'])
command[command.index(str(original))] = str(source)
command[command.index('-o')+1] = str(out/'control.o')
command += ['-I'+str(original.parent)]
payload_manifest = json.loads((a.payloads/'manifest.json').read_text())
receipts = []
for part in payload_manifest['components']:
    if part['expert'] != 0 or part['slot'] not in (0, 1, 3, 4):
        continue
    file = a.payloads/part['output']
    raw = file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != part['bytes'] or digest != part['sha256']:
        raise SystemExit('Official cached payload hash/size mismatch: '+str(file))
    receipts.append({**part, 'source_cached_file': str(file.resolve()), 'checked_sha256': digest})
if len(receipts) != 4:
    raise SystemExit('Missing official gate/up code/scale components')
lib = build/'runtime/deps/llama.cpp/ggml/src'
link = [command[0], '--offload-arch=gfx1151', str(out/'control.o'), '-L'+str(out),
        '-l:libggml-hip.so.0', '-l:libggml-base.so.0', '-L/opt/rocm/lib',
        '-lhipblas', '-lhipblaslt', '-lamdhip64', '-Wl,-rpath,'+str(out)+':/opt/rocm/lib',
        '-o', str(out/'control')]
plan = {'scope': 'one official native expert0/layer0; Q2048/4096/8192; no model mirror',
        'compile': command, 'compile_cwd': entry['directory'], 'link': link,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'harness_sha256': hashlib.sha256(harness.read_bytes()).hexdigest(),
        'payload_manifest_sha256': hashlib.sha256((a.payloads/'manifest.json').read_bytes()).hexdigest(),
        'official_payloads': receipts, 'run_requested': a.run,
        'weight_expanded_bytes': 47185920, 'native_code_scale_bytes': 12533760,
        'vendor_workspace_cap': 256 << 20, 'down_included': False,
        'timing': 'baseline conversion+fusedGU+hiddenFP8; vendor conversion+expansion+gather+twoBF16outputGEMMs+DS4routing+hiddenFP8',
        'production_edits': False}
(out/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
print('PREPARED', out, 'run_requested=', a.run)
if not a.run:
    raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lease:
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = {}
    for src in (lib/'ggml-hip/libggml-hip.so.0', lib/'libggml-base.so.0'):
        dest = out/src.name
        shutil.copyfile(src.resolve(), dest)
        frozen[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (out/'libraries.json').write_text(json.dumps(frozen, indent=2)+'\n')
    with (out/'build.log').open('w') as log:
        subprocess.run(command, cwd=entry['directory'], stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
        subprocess.run(link, stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True)
    with (out/'gdb.log').open('w') as log:
        subprocess.run(['gdb', '--return-child-result', '-q', '-batch', '-ex', 'set auto-solib-add off',
                        '-ex', 'run', '-ex', 'thread apply all bt 5', '--args', str(out/'control'), str(a.payloads.resolve())],
                       stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
