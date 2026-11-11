#!/usr/bin/env python3
"""One same-tile Q_B dimension-specialization compile gate, no GPU."""
import argparse,hashlib,json,pathlib,subprocess,time,re,collections
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--device',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();old=a.device.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);j=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for f,h in j['pins'].items():assert sha(pathlib.Path(f))==h
params=[j['selected_entry']['config'][k]for k in ['warps_m','warps_n','warp_tile_m','warp_tile_n','k_slices','single_buffer','swizzle','bits']]+[0];assert params==[8,1,1,6,4,1,8,256,0]
s='''// Wrapper-only exact shape specialization; unmodified pinned MIT headers.
#include <rocm_wmma_gemm/kernel/kernel.hpp>
using namespace rocm_wmma_gemm;
__global__ __launch_bounds__(256) void fixed_qb(float*out,const __hip_bfloat16*w,const __hip_bfloat16*x){
 gemm_impl<float,__hip_bfloat16,m_layout::col_major,m_layout::row_major,m_layout::col_major,
'''+','.join(map(str,params))+'''>(out,w,x,32768,2048,1280);
}
extern "C" void launch_external_qb(float*out,const __hip_bfloat16*w,const __hip_bfloat16*x,hipStream_t stream){
 fixed_qb<<<dim3(5632,1),dim3(256),0,stream>>>(out,w,x);
}
''';(p/'kernel.cu').write_text(s);cmd=[x.replace(str(old/'kernel.cu'),str(p/'kernel.cu')).replace(str(old/'kernel.s'),str(p/'kernel.s'))for x in j['compile']];t=time.monotonic()
with(p/'compile.log').open('w')as f:res=subprocess.run(cmd,cwd=p,stdout=f,stderr=subprocess.STDOUT,timeout=60)
(p/'compile-result.json').write_text(json.dumps({'returncode':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');assert res.returncode==0
texts={'generic':(old/'kernel.s').read_text(),'fixed':(p/'kernel.s').read_text()};arms={}
for name,text in texts.items():
 resource={k:int(re.search(r'\.'+k+r':\s+(\d+)',text)[1])for k in ['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count']};ops=[]
 for line in text.splitlines():
  line=line.split(';')[0].strip()
  if re.match(r'^(v_|s_|ds_|buffer_|global_|flat_|scratch_)',line):ops.append(line)
 counts=collections.Counter(x.split()[0]for x in ops);arms[name]={'resources':resource,'static_entries':len(ops),'WMMA':sum('wmma'in x for x in ops),'VALU':sum(x.startswith('v_')and'wmma'not in x for x in ops),'SALU_control':sum(x.startswith('s_')for x in ops),'VMEM_stores':sum(x.startswith(('global_store','buffer_store','flat_store'))for x in ops),'scratch':sum(x.startswith('scratch_')for x in ops),'opcode_counts':dict(counts),'assembly_sha256':hashlib.sha256(text.encode()).hexdigest()}
fixed=arms['fixed'];no_spill=fixed['resources']['private_segment_fixed_size']==fixed['resources']['vgpr_spill_count']==fixed['resources']['sgpr_spill_count']==fixed['scratch']==0
out={'scope':'same unmodified GEMM/tile/loads/output path; only M32768,N2048,K1280 compile-time literals move into kernel body; no arithmetic or precision change, no GPU execution','arms':arms,'no_spill_PASS':no_spill,'instruction_fraction_removed':1-fixed['static_entries']/arms['generic']['static_entries'],'code_gate':'substantial bounds/address simplification plus legal same-LDS/no-spill resource required before numerical/performance test; complete adapter1.20x gate still applies','not_claimed':'static entry counts are not executed instruction counts, cycles or speedup'};(p/'compile-analysis.json').write_text(json.dumps(out,indent=2)+'\n');(p/'plan.json').write_text(json.dumps({'compile':cmd,'source_pins':{str(f):sha(f)for f in [p/'kernel.cu',old/'plan.json',old/'kernel.s']},'upstream_pins':j['pins'],'scope':out['scope'],'shape_precondition':'only exact M32768,N2048,K1280, grid5632x1 and block256; entry accepts no variable dimensions','GPU_execution':False},indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='arms'}));print({k:{x:y for x,y in v.items()if x not in ['opcode_counts']}for k,v in arms.items()})
