from pathlib import Path
import json,hashlib,subprocess,shutil,os
r=Path(__file__).resolve().parents[1];p=Path('/home/llm-server/.cache/ds41-runs/umc-children-v1');p.mkdir(exist_ok=True)
s=(r/'bench/adjacent_hist_ffn.cpp').read_text().replace('#include <chrono>','#include <chrono>\n#include "umc_phase_protocol.h"\n#include "common/pinned_expert_storage.h"')
s=s.replace('int main(int argc,char**argv){assert(argc==2);','int main(int argc,char**argv){umc_protocol_init();assert(argc==2);').replace('for(int layer:{0,8,14,20})','for(int payload_arm=0;payload_arm<2;++payload_arm) for(int layer:{0})')
s=s.replace('ggml_cgraph *g[2]=','ggml_tensor *first_bulk=nullptr;ggml_cgraph *g[2]=')
needle='   for(int s=0;s<S;++s){auto from=ggml_view_2d(ctx,out,';assert needle in s;s=s.replace(needle,'   if(mode==0&&tile==0)first_bulk=out;\n'+needle,1)
a=s.index('  hipEvent_t a,b;CK(hipEventCreate(&a));');b=s.index('  for(int m=0;m<2;++m){poison(m);CK(hipGraphLaunch',a);s=s[:a]+'#include "umc_ffn_stage_phases.inc"\n'+s[b:];s=s.replace('}CK(hipEventDestroy(a));CK(hipEventDestroy(b));ggml_backend_buffer_free','}ggml_backend_buffer_free');s=s.replace('ggml_backend_free(backend);','ggml_backend_free(backend);umc_pass("\\"numerical_pass\\":true,\\"immutable_pass\\":true,\\"guards_pass\\":true");')
s=s.replace('const auto weights_before=weight_hash();','const auto weights_before=weight_hash();\n#include "umc_payload_backings.inc"\n')
s=s.replace('auto active_ptr=compact_ptr;','auto active_ptr=payload_arm?mapped_compact:compact_ptr;')
s=s.replace('active_ptr[p*E+e]=native_ptr[p*E+ni]','active_ptr[p*E+e]=(payload_arm?mapped_native:native_ptr)[p*E+ni]')
s=s.replace('assert(weights_before==weight_hash());','assert(weights_before==weight_hash());assert(mapped_before==mapped_hash());CK(hipDeviceSynchronize());mapped_owners.clear();assert(mapped_budget.stats()[0]==0 && mapped_budget.physical_bytes()==0);fprintf(stderr,"MAPPED_REFUND complete=1 used=0 physical=0\\n");')
s=s.replace('for(int payload_arm=0;', 'std::vector<float> native_payload_reference;\n for(int payload_arm=0;',1)
s=s.replace('for(int layer:{0}){','for(int layer:{0}){rng.seed(17777);',1)
s=s.replace('compare("pre");','compare("pre");if(payload_arm){assert(native_payload_reference.size()==reference.size());assert(!std::memcmp(native_payload_reference.data(),reference.data(),reference.size()*4));fprintf(stderr,"BACKING_EQUIVALENCE full_output_words=%zu bitexact=1\\n",reference.size());}else native_payload_reference=reference;',1)
source=p/'umc_ffn_child.cpp';source.write_text(s)
base=Path('/home/llm-server/.cache/ds41-runs/adjacent-hist-ffn-v1');plan=json.loads((base/'plan.json').read_text());cmd=plan['compile'][:];cmd=[str(source) if x.endswith('/bench/adjacent_hist_ffn.cpp') else x for x in cmd];cmd.insert(1,'-I'+str(r/'bench'));cmd.insert(1,'-I'+str(r/'runtime/src'));cmd[cmd.index('-o')+1]=str(p/'ffn-child')
cal=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','--offload-arch=gfx1151','-std=c++20',str(r/'bench/umc_memory_child.cu'),'-I'+str(r/'bench'),'-o',str(p/'memory-child')]
for name,c in [('memory',cal),('ffn',cmd)]:
 (p/f'{name}-compile.json').write_text(json.dumps(c,indent=2))
 with (p/f'{name}-compile.log').open('w') as f:x=subprocess.run(c,stdout=f,stderr=subprocess.STDOUT,timeout=180)
 print(name,'compile',x.returncode,flush=True)
 if x.returncode:print((p/f'{name}-compile.log').read_text()[-7000:]);raise SystemExit(x.returncode)
# No execution or GPU initialization. Parent freezes full environment/pins next.
print(p)
# Freeze two unprivileged jobs; this does not execute either child.
main=Path('/home/llm-server/ds41-adaptive-runtime');env=json.loads((main.parent/'ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1/launch-receipt.json').read_text())['environment'];env={k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_'))};env.update({'LD_LIBRARY_PATH':str(base/'lib')+':/opt/rocm/lib','DS41_FFN_NATIVE_DIR':str(Path('/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads')),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PATH':'/usr/bin:/opt/rocm/bin','HOME':'/home/llm-server'})
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
common={str(r/f):sha(r/f) for f in ['bench/umc_phase_protocol.h','bench/umc_memory_child.cu','bench/umc_ffn_stage_phases.inc','bench/umc_payload_backings.inc','runtime/src/common/pinned_expert_storage.h','runtime/src/common/expert_payload_accounting.h','bench/adjacent_hist_ffn.cpp','bench/prepare_umc_children.py']}
for f in (base/'lib').iterdir():
 if f.is_file():common[str(f)]=sha(f)
for name in ['memory','ffn']:
 x=subprocess.run(['ldd','-r',str(p/(name+'-child'))],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(p/f'{name}-ldd-r.log').write_text(x.stdout);assert x.returncode==0 and 'undefined symbol' not in x.stdout and 'not found' not in x.stdout
 for line in x.stdout.splitlines():
  if '=>' in line:
   fields=line.split('=>',1)[1].strip().split()
   if fields and fields[0].startswith('/') and Path(fields[0]).is_file():common[fields[0]]=sha(fields[0])
 if name=='ffn':
  for lib in ['ggml','ggml-base','ggml-hip']:assert str(base/'lib'/f'lib{lib}.so.0') in x.stdout
payload=Path(env['DS41_FFN_NATIVE_DIR']);stagepins=common.copy();stagepins[str(source)]=sha(source);stagepins[str(base/'weights.inc')]=sha(base/'weights.inc');stagepins[str(base/'layer0.bin')]=sha(base/'layer0.bin')
for e in range(48):
 for slot in range(6):
  f=payload/f'expert-{e}-{slot}.bin';stagepins[str(f)]=sha(f)
memphases=['idle_before','read_512MiB','read_1GiB','read_2GiB','write_512MiB','write_1GiB','write_2GiB','read_cache_8MiB','idle_after'];stagephases=[arm+'_'+role for arm in ['native_payload','mapped_payload'] for role in ['compactGU_BIG','compactDOWN_BIG','nativeGU_BIG','nativeDOWN_BIG']]
jobs=[]
for name,phases,pins in [('memory',memphases,common),('ffn',stagephases,stagepins)]:
 exe=p/(name+'-child');pins=dict(pins);pins[str(exe)]=sha(exe)
 job={'name':name,'uid':1001,'gid':1001,'argv':[str(exe)]+([str(base)] if name=='ffn' else []),'environment':env,'pins':pins,'phases':[{'name':phase,'timeout_s':30} for phase in phases],'startup_timeout_s':90,'exit_timeout_s':30,'status':'PREPARED_ONLY_NOT_GPU_QUALIFIED','scope':'memory calibration fixed1024passes / warm current-library BIG-only FFN stages; numerical checks after ACK outside counter windows'}
 (p/(name+'-job.json')).write_text(json.dumps(job,indent=2));jobs.append(job)
(p/'jobs.json').write_text(json.dumps(jobs,indent=2));print('FROZEN jobs',p/'jobs.json',flush=True)
