#!/usr/bin/env python3
"""Prepare ONE source/ABI-pinned host-only fixture; no build/run unless explicit."""
import argparse,hashlib,json,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--build',type=Path,default=Path('/home/llm-server/ds41-adaptive-runtime/build/server'));a=p.parse_args()
repo=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve();main=Path('/home/llm-server/ds41-adaptive-runtime');frozen=Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime');receipt=json.loads((frozen.parent/'snapshot-receipt.json').read_text())
assert subprocess.check_output(['git','-C',str(repo),'diff','bfbfe642','--','runtime'],text=True)==''
for name,h in receipt['files'].items():assert hashlib.sha256((frozen/name).read_bytes()).hexdigest()==h
# Parent approved current archive31c025ca after checking no existing header/layout changes.
changes=subprocess.check_output(['git','-C',str(main),'diff','--name-status','bfbfe642','31c025ca','--','runtime'],text=True)
for line in changes.splitlines():
 status,name=line.split('\t')[:2]
 if name.endswith(('.h','.cuh','.hpp')):assert status=='A',line
entries=json.loads((build/'compile_commands.json').read_text());e=next(e for e in entries if e['file'].endswith('/deepseek4_graph.cpp'));cmd=shlex.split(e['command']);cmd[cmd.index(e['file'])]=str(repo/'bench/check_ffn_fused64_overlap.cpp');cmd=[v.replace(str(main/'runtime'),str(repo/'runtime')) for v in cmd];cmd[cmd.index('-o')+1]=str(out/'fixture.o');cmd=[v for v in cmd if v not in ['-DNDEBUG','-MD','-MMD']];cmd+=['-UNDEBUG']
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-prefill-metadata-sizing'],text=True).strip().splitlines()[-1];assert line.startswith(': && ') and line.endswith(' && :');link=shlex.split(line[5:-5]);old=next(v for v in link if v.endswith('check_prefill_metadata_sizing.cpp.o'));link[link.index(old)]=str(out/'fixture.o');link[link.index('-o')+1]=str(out/'check-overlap');hashes={}
for i,v in enumerate(link):
 if v.endswith('.a') and (build/v).exists():
  src=build/v;dest=out/src.name;shutil.copy2(src,dest);hashes[str(dest)]=hashlib.sha256(dest.read_bytes()).hexdigest();link[i]=str(dest)
 elif 'libggml' in v and '.so' in v:
  name=Path(v).name.split('.so')[0]+'.so.0';link[i]=str(frozen/name)
 elif v.startswith('-Wl,-rpath,'):link[i]='-Wl,-rpath,'+str(frozen)
link+=['-Wl,-Map,'+str(out/'link.map')]
plan=dict(source_base='bfbfe6421bc57c90a27349ad46dbfbac5ebad7ad',CPU_archive_build_commit='31c025ca',CPU_archive_build_session=97382,archive_hashes=hashes,runtime_receipt=receipt,existing_header_ABI_changes=False,source_changes=changes,compile=cmd,link=link,cwd=str(build),fixture_sha256=hashlib.sha256((repo/'bench/check_ffn_fused64_overlap.cpp').read_bytes()).hexdigest())
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(out/'compile.sh').write_text('set -eu\ncd '+shlex.quote(str(build))+'\n'+shlex.join(cmd)+'\n'+shlex.join(link)+'\n')
env=json.loads((repo/'docs/evidence/four-stream-prefill/ar-envelope-environment.json').read_text());env.update(LD_LIBRARY_PATH=f'{frozen}:/home/llm-server/.cache/ds41-sdk-attach-7.14/lib:/opt/rocm/lib',LUCE_HIP_NO_AUTO_UMA='1',GGML_CUDA_EAGER_REPLAY='0',GGML_CUDA_DS41_PREFILL_FUSED64='1',LUCE_DS41_HIP_BLOCKING_WAIT='1');env.pop('LD_PRELOAD',None);(out/'environment.json').write_text(json.dumps(env,indent=2)+'\n');run=['env',*[f'{k}={v}' for k,v in env.items()],'gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','info sharedlibrary','--args',str(out/'check-overlap'),'--run','/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads'];(out/'run.sh').write_text('set -eu\nunset LD_PRELOAD ROCPROFILER_PRELOAD_LIBRARIES ROCP_TOOL_LIB HSA_TOOLS_LIB\n'+shlex.join(run)+'\n');print(out)
