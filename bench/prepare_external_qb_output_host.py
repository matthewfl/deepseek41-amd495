#!/usr/bin/env python3
"""Build paired original/coalesced F32/coalesced BF16 output controls."""
import argparse,hashlib,json,pathlib,subprocess,time,re
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--original',type=pathlib.Path,required=True);ap.add_argument('--candidate',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();old=a.original.resolve();candidate=a.candidate.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();cp=json.loads((candidate/'plan.json').read_text());original=json.loads((old/'plan.json').read_text());include=pathlib.Path(cp.get('include_directory',str(candidate/'include')));expected_lds=cp.get('geometry',{}).get('LDS_bytes',32256)
for f,h in cp['source_pins'].items():assert sha(pathlib.Path(f))==h
assembly=(candidate/'kernel.s').read_text();resources=[]
for block in assembly.split('  - .args:')[1:]:
 if '.name:'in block:
  q={k:int(re.search(r'\.'+k+r':\s+(\d+)',block)[1])for k in ['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count']};q['name']=re.search(r'\.name:\s+(\S+)',block)[1];assert q['group_segment_fixed_size']==expected_lds and q['private_segment_fixed_size']==q['vgpr_spill_count']==q['sgpr_spill_count']==0;resources.append(q)
assert len(resources)==2 and set(re.findall(r'v_wmma_\S+',assembly))=={'v_wmma_f32_16x16x16_bf16'}
s=(old/'host.cu').read_text();s=s.replace('#include <hipblaslt/hipblaslt.h>','extern "C" void launch_external_qb_coalesced_f32(float*,const __hip_bfloat16*,const __hip_bfloat16*,hipStream_t);\nextern "C" void launch_external_qb_coalesced_bf16(__hip_bfloat16*,const __hip_bfloat16*,const __hip_bfloat16*,hipStream_t);\n#include <hipblaslt/hipblaslt.h>',1)
anchor='static float bf16(uint16_t bits)';ix=s.index(anchor);s=s[:ix]+'''struct GuardedBuffer {void*raw=nullptr,*p=nullptr;size_t bytes;explicit GuardedBuffer(size_t n):bytes(n){HIP(hipMalloc(&raw,n+512));p=(char*)raw+256;HIP(hipMemset(raw,0xa7,256));HIP(hipMemset((char*)p+n,0xa7,256));}void check(){uint8_t v[512];HIP(hipMemcpy(v,raw,256,hipMemcpyDeviceToHost));HIP(hipMemcpy(v+256,(char*)p+bytes,256,hipMemcpyDeviceToHost));for(auto b:v)if(b!=0xa7)throw std::runtime_error("BF16 output guard overwritten");}~GuardedBuffer(){if(raw&&hipFree(raw)!=hipSuccess)std::abort();}};
'''+s[ix:]
needle='bx(nx*2),by(ny*2),y(ny*4);';assert s.count(needle)==1;s=s.replace(needle,'bx(nx*2),y(ny*4);GuardedBuffer by(ny*2);')
anchor=' auto external_whole=[&]';ix=s.index(anchor);s=s[:ix]+''' auto coalesced_f32_gemm=[&]{launch_external_qb_coalesced_f32(external_result,static_cast<const __hip_bfloat16*>(bw.p),static_cast<const __hip_bfloat16*>(bx.p),stream);HIP(hipGetLastError());};
 auto coalesced_f32_adapter=[&]{coalesced_f32_gemm();to_x(external_result,static_cast<nv_bfloat16*>(by.p),ny,stream);};
 auto coalesced_bf16_gemm=[&]{launch_external_qb_coalesced_bf16(static_cast<__hip_bfloat16*>(by.p),static_cast<const __hip_bfloat16*>(bw.p),static_cast<const __hip_bfloat16*>(bx.p),stream);HIP(hipGetLastError());};
 auto coalesced_f32_whole=[&]{convert(0);coalesced_f32_adapter();restore(0);};
 auto coalesced_bf16_whole=[&]{convert(0);coalesced_bf16_gemm();restore(0);};
'''+s[ix:]
s=s.replace(' auto check_arm=[&](bool ext){',' std::vector<float> strict_external(ny);\n auto check_arm=[&](int ext){',1);s=s.replace('  if(ext)external_adapter();else alternative(best,0);','  if(ext==1)external_adapter();else if(ext==2)coalesced_f32_adapter();else if(ext==3)coalesced_bf16_gemm();else alternative(best,0);',1)
anchor='  double err=0,energy=0,maxabs=0;';assert s.count(anchor)==1;s=s.replace(anchor,'''  by.check();if(ext==1)strict_external=pre_candidate;if(ext>=2&&std::memcmp(strict_external.data(),pre_candidate.data(),ny*4))throw std::runtime_error("coalesced full BF16 boundary differs from original F32 adapter");
'''+anchor,1)
s=s.replace(' check_arm(false);check_arm(true);',' check_arm(0);check_arm(1);check_arm(2);check_arm(3);');s=s.replace('arms=rocblas,Lt_fixed,external','arms=rocblas,Lt_fixed,original,coalescedF32,coalescedBF16');s=s.replace('do{whole_roc();whole_lt();external_whole();','do{whole_roc();whole_lt();external_whole();coalesced_f32_whole();coalesced_bf16_whole();',1)
s=s.replace('std::vector<double> raw[3],complete[3];double raw_total[3]={},complete_total[3]={};','std::vector<double> raw[5],complete[5];double raw_total[5]={},complete_total[5]={};')
s=s.replace('raw_fns[3]={[&]{ordinary(0);},[&]{alternative(best,0);},external_gemm}', 'raw_fns[5]={[&]{ordinary(0);},[&]{alternative(best,0);},external_gemm,coalesced_f32_gemm,coalesced_bf16_gemm}')
s=s.replace('all_fns[3]={whole_roc,whole_lt,external_whole}','all_fns[5]={whole_roc,whole_lt,external_whole,coalesced_f32_whole,coalesced_bf16_whole}')
s=s.replace('for(int x=0;x<3;++x){int arm=(x+pass)%3;','for(int x=0;x<5;++x){int arm=(x+pass)%5;')
s=s.replace('external_ms=%.9g\\n",pass,raw[0].back(),raw[1].back(),raw[2].back()', 'external_ms=%.9g coalesced_f32_ms=%.9g coalesced_bf16_ms=%.9g\\n",pass,raw[0].back(),raw[1].back(),raw[2].back(),raw[3].back(),raw[4].back()')
s=s.replace('external_ms=%.9g\\n",pass,complete[0].back(),complete[1].back(),complete[2].back()', 'external_ms=%.9g coalesced_f32_ms=%.9g coalesced_bf16_ms=%.9g\\n",pass,complete[0].back(),complete[1].back(),complete[2].back(),complete[3].back(),complete[4].back()')
s=s.replace('for(int arm=0;arm<3;++arm)std::printf','for(int arm=0;arm<5;++arm)std::printf');assert 'raw_fns[5]'in s and s.count('check_arm(3)')==2 and s.count('coalesced_bf16_ms=')==2
geometry=cp.get('geometry');issued=177.16740096
if geometry:
 M,N,K=(geometry[k]for k in ['M','N','K']);bm,bn,_=geometry['tile'];issued=2*((M+bm-1)//bm*bm)*((N+bn-1)//bn*bn)*K/1e9
s=s.replace('external_issued_GF=177.16740096','external_issued_GF=%.12g').replace('raw_total[arm],complete_total[arm],(ny+128)*4','raw_total[arm],complete_total[arm],(arm>=3?'+repr(issued)+':177.16740096),(ny+128)*4')
(p/'host.cu').write_text(s)
commands={};cmd=original['commands']['kernel'].copy();cmd=[x.replace(str(old/'kernel.cu'),str(candidate/'kernel.cu')).replace(str(old/'kernel.o'),str(p/'coalesced.o'))for x in cmd];cmd=[x.replace(str(pathlib.Path.home()/'.cache/ds41-external/rocm_wmma_gemm/rocm_wmma_gemm/include'),str(include))for x in cmd];commands['kernel']=cmd
cmd=original['commands']['host'].copy();cmd=[x.replace(str(old/'host.cu'),str(p/'host.cu')).replace(str(old/'host.o'),str(p/'host.o'))for x in cmd];commands['host']=cmd
cmd=original['commands']['link'].copy();cmd=[x.replace(str(old/'host.o'),str(p/'host.o')).replace(str(old/'external-output-b'),str(p/'external-output-b'))for x in cmd];cmd.insert(cmd.index(str(old/'kernel.o'))+1,str(p/'coalesced.o'));commands['link']=cmd
runner=(old/'run.py').read_text();runner=runner.replace("sha(out/'host.cu')","sha(out/'host.cu')");(p/'run.py').write_text(runner)
pins={str(f):sha(f)for f in [p/'host.cu',p/'run.py',candidate/'kernel.cu',candidate/'kernel.s',include/'rocm_wmma_gemm/kernel/kernel.hpp',old/'kernel.o',*sorted(include.rglob('*.hpp'))]};(p/'plan.json').write_text(json.dumps({'commands':commands,'pins':pins,'compile_resource_gate':resources,'candidate_plan':str(candidate/'plan.json'),'arms':{'0':'rocBLAS BF16out','1':'fixedLt1078 BF16out','2':'original external F32out + separate BF16 conversion','3':'coalesced F32out + separate BF16 conversion','4':'coalesced BF16out, unchanged F32 accumulation'},'gates':['All original full67M finite/FP64/immutable/scratch checks plus guarded BF16 output.','Both new arms full bitexact at promoted BF16 boundary to original external, before and after timing.','All-cost original MXFP8 decode/inputBF16 conversion/finalF32 promotion; only arm4 omits the now-internal result conversion.','At least1.20x complete adapter vs fastest vendor, consistent rotated windows; no model integration from raw or static gains.'],'scope':cp['scope']+' F32 scratch remains allocated identically across arms for fair same-process residency; arm4 does not access it. No production admission proof.','GPU_execution':False},indent=2)+'\n')
results=[]
for role,cmd in commands.items():
 t=time.monotonic()
 with(p/(role+'-build.log')).open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=60)
 results.append({'role':role,'returncode':res.returncode,'seconds':time.monotonic()-t});(p/'build-results.json').write_text(json.dumps(results,indent=2)+'\n');assert res.returncode==0,(role,res.returncode)
print(p,flush=True)
