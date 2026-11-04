#!/usr/bin/env python3
"""Build only by default; --run requires an explicitly released GPU window.
Includes the real graph.cpp to access original static cached-FFN definition.
Uses existing Ninja link recipe without invoking or modifying the main build.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shlex
import subprocess
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',type=Path,required=True)
p.add_argument('--source-root',type=Path,required=True,help='Paired runtime source matching archive/headers')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--run',action='store_true')
p.add_argument('--case',choices=['graph','lease'],default='graph')
a=p.parse_args();build=a.build.resolve();source=a.source_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
fixture=Path(__file__).resolve().with_name('check_packed_prefill_ffn_numerics.cpp' if a.case=='graph' else 'check_active_prefill_lease.cpp')
entries=json.loads((build/'compile_commands.json').read_text())
suffix='/deepseek4_graph.cpp' if a.case=='graph' else '/check_registry_coverage.cpp'
e=next(x for x in entries if x['file'].endswith(suffix))
command=shlex.split(e['command']);command[command.index(e['file'])]=str(fixture)
# Prefer the explicitly paired source headers to the caller's private branch.
old_root=Path(next(x['file'] for x in entries if x['file'].endswith('/deepseek4_graph.cpp'))).parents[3]
command=[v.replace(str(old_root/'runtime'),str(source/'runtime')) for v in command]
obj=out/'fixture.o';command[command.index('-o')+1]=str(obj)
for flag in ['-MF','-MT','-MQ']:
 while flag in command:
  i=command.index(flag);del command[i:i+2]
command=[v for v in command if v not in ['-DNDEBUG','-MD','-MMD']];command+=['-UNDEBUG']
# This existing test links the same graph translation unit + supporting archive.
target='ds41-prefill-metadata-sizing' if a.case=='graph' else 'ds41-gpu-registry_coverage'
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands',target],text=True).strip().splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :')
link=shlex.split(line[5:-5]);old_obj=next(v for v in link if v.endswith('check_prefill_metadata_sizing.cpp.o' if a.case=='graph' else 'check_registry_coverage.cpp.o'))
link[link.index(old_obj)]=str(obj);binary=out/('check-packed-prefill-ffn-numerics' if a.case=='graph' else 'check-active-prefill-lease');link[link.index('-o')+1]=str(binary)
manifest={'case':a.case,'compile':command,'link':link,'cwd':str(build),'fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),
 'graph_sha256':hashlib.sha256((source/'runtime/src/deepseek4/deepseek4_graph.cpp').read_bytes()).hexdigest()}
(out/'command.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (out/'compile.log').open('w') as f:subprocess.run(command,cwd=e['directory'],stdout=f,stderr=subprocess.STDOUT,check=True)
with (out/'link.log').open('w') as f:subprocess.run(link,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
manifest['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest();(out/'command.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Compiled only:',binary)
if a.run:
 # Freeze paired libraries externally or hold main-build mutation off for this
 # bounded window; command records exact source/binary provenance.
 with (out/'results.log').open('w') as f:subprocess.run(['flock','-w120',str(Path.home()/'.cache/ds41-gpu.lock'),'timeout','180s',str(binary),'--run'],cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,env=os.environ.copy())
 print((out/'results.log').read_text())
