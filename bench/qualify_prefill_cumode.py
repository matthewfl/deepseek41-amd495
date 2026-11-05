#!/usr/bin/env python3
"""One private MMB object: only -mcumode differs from a frozen WGP baseline."""
import argparse, hashlib, json, os, pathlib, re, shlex, shutil, signal, subprocess
P=pathlib.Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',type=P,required=True);p.add_argument('--output',type=P,required=True)
p.add_argument('--frozen',type=P,default=P('/home/llm-server/.cache/ds41-runs/prefill-bn256'))
p.add_argument('--fixture',type=P,default=P('/home/llm-server/.cache/ds41-runs/prefill-bn256-qualification'))
p.add_argument('--run',action='store_true');p.add_argument('--reuse-build',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def run(cmd,log,timeout=90,**kw):
 with open(out/log,'w') as f,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,**kw) as proc:
  try:code=proc.wait(timeout=timeout)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise
  assert code==0,(cmd,code,log)
entry=next(x for x in json.loads((a.build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'))
compile=shlex.split(entry['command']);source=P(entry['file']);oldobj=compile[compile.index('-o')+1]
assert '-mcumode' not in compile and '-mno-cumode' not in compile
# Do not write dependency outputs into the shared build.
for flag in ['-MT','-MF']:
 if flag in compile:i=compile.index(flag);del compile[i:i+2]
if '-MD' in compile:compile.remove('-MD')
obj=out/'mmb-cumode.o';compile[compile.index('-o')+1]=str(obj);compile.append('-mcumode')
base=a.frozen/'baseline/lib';backend=base/'ggml-hip/libggml-hip.so.0.9.11'
current=a.build/'runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'
assert sha(current)==sha(backend),'Frozen baseline must equal current paired backend'
assert sha(source)==json.loads((a.frozen/'variant/build.json').read_text())['source_sha256']
line=subprocess.check_output(['ninja','-C',str(a.build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'],text=True).splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :')
link=shlex.split(line[5:-5]);link[link.index(oldobj)]=str(obj)
lib=out/'lib';hiplib=lib/'ggml-hip';hiplib.mkdir(parents=True,exist_ok=True)
link[link.index('-o')+1]=str(hiplib/'libggml-hip.so.0.9.11')
manifest=dict(scope='private compiler-mode A/B; no production mutation',compile=compile,link=link,source=str(source),source_sha256=sha(source),baseline_sha256=sha(backend),gpu_property_count='not queried; HIP MP occupancy units unverified')
if a.reuse_build:
 previous=json.loads((out/'plan.json').read_text())
 assert previous['compile']==compile and previous['source_sha256']==sha(source)
 assert previous['object_sha256']==sha(obj) and previous['candidate_sha256']==sha(hiplib/'libggml-hip.so.0.9.11')
(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
if not a.run:print('Prepared only',out/'plan.json');raise SystemExit
if not a.reuse_build:
 for f in base.glob('libggml*.so*'):
  d=lib/f.name
  if d.exists() or d.is_symlink():d.unlink()
  if f.is_symlink():d.symlink_to(f.readlink())
  else:shutil.copy2(f,d)
 run(compile,'compile.log',cwd=entry['directory']);run(link,'link.log',cwd=a.build)
 for name in ['libggml-hip.so','libggml-hip.so.0']:
  d=hiplib/name
  if d.exists() or d.is_symlink():d.unlink()
  d.symlink_to('libggml-hip.so.0.9.11')
 run(['objcopy','--dump-section','.hip_fatbin='+str(out/'fatbin'),str(obj)],'extract.log')
 run(['/opt/rocm/llvm/bin/clang-offload-bundler','-unbundle','-type=o','-targets=hipv4-amdgcn-amd-amdhsa--gfx1151','-input='+str(out/'fatbin'),'-output='+str(out/'gfx1151.hsaco')],'unbundle.log')
 run(['/opt/rocm/llvm/bin/llvm-readobj','--notes',str(out/'gfx1151.hsaco')],'metadata.txt')
def metadata(path):
 result={}
 for block in P(path).read_text().split('  - .args:'):
  name=re.search(r'\.name:\s+(\S+)',block)
  if name:result[name[1]]={k:int(v) for k,v in re.findall(r'\.(workgroup_processor_mode|wavefront_size|group_segment_fixed_size|private_segment_fixed_size|vgpr_count|sgpr_spill_count|vgpr_spill_count):\s*(\d+)',block)}
 return result
baseline=metadata(a.frozen.parent/'prefill-native-big-baseline/kernel-metadata.txt');candidate=metadata(out/'metadata.txt')
assert candidate.keys()==baseline.keys(),'Kernel roster changed'
changes=[]
for name,r in candidate.items():
 assert baseline[name]['workgroup_processor_mode']==1 and r['workgroup_processor_mode']==0,(name,r)
 old={k:v for k,v in baseline[name].items() if k!='workgroup_processor_mode'}
 new={k:v for k,v in r.items() if k!='workgroup_processor_mode'}
 if old!=new:changes.append(dict(kernel=name,baseline=old,candidate=new))
(out/'resources.json').write_text(json.dumps(dict(kernels=len(candidate),changes=changes),indent=2)+'\n')
assert all('mmb_dense_kernel' in r['kernel'] or 'ds41_hilo_dense' in r['kernel'] for r in changes), 'Exercised bulk resources changed'
manifest['object_sha256']=sha(obj);manifest['candidate_sha256']=sha(hiplib/'libggml-hip.so.0.9.11')
(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
results={}
for total in [8192,16384]:
 binary=out/('benchmark-'+str(total));src=a.fixture/'prefill_ffn_four_chunks.cpp'
 command=['/usr/bin/c++','-O3','-UNDEBUG','-D__HIP_PLATFORM_AMD__','-DGGML_USE_HIP','-DDS41_PREFILL_MEMBER_ROWS='+str(total//4),'-DDS41_PREFILL_NATIVE_EXPERTS=48','-std=c++20','-I'+str(a.fixture/'headers/include'),'-I'+str(a.fixture/'headers/src'),'-I/opt/rocm/include',str(src),'-L'+str(base),'-L'+str(base/'ggml-hip'),'-L/opt/rocm/lib','-Wl,-rpath,'+str(base),'-Wl,-rpath,'+str(base/'ggml-hip'),'-lggml','-lggml-base','-lggml-hip','-lamdhip64','-o',str(binary)]
 run(command,'fixture-compile-'+str(total)+'.log')
 outputs=[]
 for label,library in [('baseline',base),('candidate',lib)]:
  env=os.environ.copy();env.update(LD_LIBRARY_PATH=f'{library}:{library}/ggml-hip:/opt/rocm/lib',DS41_FFN_NATIVE_DIR='/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads',DS41_FFN_EVENT_REPEATS='5',DS41_FFN_OUTPUT_DUMP=str(out/f'{label}-{total}.bin'))
  for k in ['LUCE_DS4_ROCTX','LUCE_DS41_PROFILE_DECODE_ONLY','DS41_FFN_CHECK_ONLY']:env.pop(k,None)
  log=f'{label}-{total}.log'
  run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),'--run'],log,timeout=90,env=env)
  text=(out/log).read_text();assert 'exited normally' in text and 'Program received signal' not in text
  rows=[dict(re.findall(r'(\w+)=([^ ]+)',l)) for l in text.splitlines() if l.startswith('RESULT ')]
  assert len(rows)==3 and all(x['bitexact']=='1' and float(x['NMSE'])==0 and float(x['maxabs'])==0 and float(x['replay_NMSE'])==0 for x in rows)
  results[f'{label}-{total}']=rows;outputs.append(out/f'{label}-{total}.bin')
 assert outputs[0].stat().st_size==3*total*5120*4
 with outputs[0].open('rb') as x,outputs[1].open('rb') as y:
  while True:
   b=x.read(8<<20);assert b==y.read(8<<20),'Cross-mode output mismatch'
   if not b:break
 results[f'bitexact-{total}']=True
 (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
