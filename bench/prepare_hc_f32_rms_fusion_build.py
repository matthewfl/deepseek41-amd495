#!/usr/bin/env python3
"""Freeze existing backend objects and emit two-TU build plan; never compile/run."""
import argparse,hashlib,json,pathlib,shlex,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(exist_ok=False);tree=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server';frozen=pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-v4/runtime';sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest();hiprel='runtime/deps/llama.cpp/ggml/src/ggml-hip';hip=build/hiprel/'libggml-hip.so.0.9.11';assert sha(hip)==sha(frozen/'libggml-hip.so.0.9.11')=='3408def8749023d0b2383e769744afa4277299a14b2c1ce1054455a8f98da987'
rows=subprocess.check_output(['ninja','-C',str(build),'-t','commands',str(pathlib.Path(hiprel)/'libggml-hip.so.0')],text=True).splitlines();r=shlex.split([r for r in rows if ' -shared ' in r][-1]);r=r[r.index('/opt/rocm/lib/llvm/bin/clang++'):];r=r[:r.index('&&')];objects=[v for v in r if v.endswith('.o')];assert len(objects)==234
for d in ['objects','baseline','candidate','temps']:(out/d).mkdir()
pins={};mapping={}
for v in objects:
 source=build/v;dest=out/'objects'/source.name
 assert not dest.exists();shutil.copy2(source,dest);pins[str(dest)]=sha(dest);mapping[v]=str(dest)
for f in frozen.iterdir():
 if f.is_file() and not f.is_symlink():
  for arm in ['baseline','candidate']:
   dest=out/arm/f.name;shutil.copy2(f,dest);pins[str(dest)]=sha(dest)
# SONAME lookup must resolve the newly linked candidate, never the copied baseline.
for source in frozen.iterdir():
 if source.is_symlink():
  for arm in ['baseline','candidate']:(out/arm/source.name).symlink_to(source.resolve().name)
commands=[];compdb=json.loads((build/'compile_commands.json').read_text())
for name in ['ds4-hc.cu','ggml-cuda.cu']:
 row=next(x for x in compdb if x['file'].endswith('/ggml-cuda/'+name));cmd=shlex.split(row['command']);newobj=out/'candidate'/(name+'.o');cmd=[v.replace(str(main),str(tree)) for v in cmd];cmd[cmd.index('-o')+1]=str(newobj);cmd.insert(1,'--save-temps=obj');commands.append(cmd)
 obj=next(v for v in objects if v.endswith('/'+name+'.o'));mapping[obj]=str(newobj)
link=[mapping.get(v,v) for v in r];link[link.index('-o')+1]=str(out/'candidate/libggml-hip.so.0.9.11')
for i,v in enumerate(link):
 if v.startswith('-Wl,-rpath,'):link[i]='-Wl,-rpath,$ORIGIN:/opt/rocm/lib'
 elif v=='runtime/deps/llama.cpp/ggml/src/libggml-base.so.0.9.11':link[i]=str(out/'candidate/libggml-base.so.0.9.11')
for cmd in commands+[link]:assert not any(v in ['-ffast-math','-Ofast','-ffinite-math-only','-funsafe-math-optimizations'] for v in cmd)
sourcepins={str(tree/p):sha(tree/p) for p in ['runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds4-hc.cu','runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds4-hc.cuh','runtime/deps/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu','runtime/deps/llama.cpp/ggml/src/ggml-cuda/common.cuh','runtime/deps/llama.cpp/ggml/include/ggml.h','runtime/deps/llama.cpp/ggml/include/ggml-cuda.h']}
abi_paths=['runtime/deps/llama.cpp/ggml/src/ggml-cuda/common.cuh','runtime/deps/llama.cpp/ggml/include/ggml.h','runtime/deps/llama.cpp/ggml/include/ggml-cuda.h','runtime/deps/llama.cpp/ggml/include/ggml-cuda-workspace.h']
abi_equal={p:sha(tree/p)==sha(main/p) for p in abi_paths};assert all(abi_equal.values())
result={'ABI_header_equal_current_main':abi_equal,'scope':'freeze+plan only; no compile/GPU','source_HEAD':subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'],text=True).strip(),'source_pins':sourcepins,'frozen_pins':pins,'baseline_HIP_DSO_sha256':sha(hip),'commands':commands+[link],'cwd':str(out/'temps'),'object_count':234,'replacement_objects':['ds4-hc.cu.o','ggml-cuda.cu.o'],'math_flags':'production -O3 -DNDEBUG -std=c++17; no fastmath/Ofast/finiteonly/unsafe; default contraction retained as in qualified standalone','qualification_source':'hc_f32_rms_dot_packet.cu qualified partial only; finish/mathgeometry unchanged','not_claimed':['ABI runtime qualification','device ISA/body equivalence before compilation','fusion actually executes','poolcapture/refund qualification'],'GPU_executed':False};(out/'plan.json').write_text(json.dumps(result,indent=2)+'\n');print(out/'plan.json')
