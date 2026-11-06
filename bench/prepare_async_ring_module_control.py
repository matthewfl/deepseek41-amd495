#!/usr/bin/env python3
"""Source-only split-build preparation. No compilation or GPU execution.
Baseline is loaded from the qualified immutable HSACO, never rebuilt.
"""
import argparse,hashlib,json,pathlib,shlex,shutil
p=argparse.ArgumentParser();p.add_argument('--frozen',type=pathlib.Path,required=True);p.add_argument('--candidate',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);f=a.frozen.resolve();old=json.loads((f/'plan.json').read_text());sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
for n in ['kernel.hsaco','libggml-hip.so.0','libggml-base.so.0']:
 shutil.copyfile(f/n,out/('baseline.hsaco' if n=='kernel.hsaco' else n))
shutil.copyfile(a.candidate,out/'candidate.cu')
s=(f/'host.inc').read_text();begin=s.index('__global__');end=s.index('static float probe_event',begin);s=s[:begin]+s[end:]
# Keep all data generation, tails, raw-F32 output, full comparisons, FP64 spots,
# protocol status and ABBA event windows unchanged.
s=s.replace('#include "ggml-quants.h"','#include <hip/hip_runtime.h>\n#include "ggml-quants.h"\n#include <cmath>')
s=s.replace(' setvbuf(stdout,nullptr,_IONBF,0);',''' setvbuf(stdout,nullptr,_IONBF,0);
 hipModule_t bm,cm;hipFunction_t baseline,candidate;
 PCHECK(hipModuleLoad(&bm, "BASELINE_PATH"));PCHECK(hipModuleLoad(&cm,"CANDIDATE_PATH"));
 PCHECK(hipModuleGetFunction(&baseline,bm,"_Z15baseline_gu_rawPKhS0_PKtPKiPfS5_ii"));
 PCHECK(hipModuleGetFunction(&candidate,cm,"compact_gu_async_weight_ring_probe"));
'''.replace('BASELINE_PATH',str(out/'baseline.hsaco')).replace('CANDIDATE_PATH',str(out/'candidate.hsaco')))
start=s.index(' auto base=');end=s.index(' auto check_status=',start)
s=s[:start]+''' auto launch=[&](bool cand){void*gp=g.p,*up=u.p,*xp=x.p,*ip=dids.p,*og=cand?cg.p:bg.p,*ou=cand?cu.p:bu.p,*sp=protocol.p;int nc=N,ar=M;
 void*args[]={&gp,&up,&xp,&ip,&og,&ou,&nc,&ar,&sp};
 PCHECK(hipModuleLaunchKernel(cand?candidate:baseline,E,1,1,cand?384:256,1,1,0,nullptr,args,nullptr));};
 auto base=[&]{launch(false);};auto next=[&]{launch(true);};
'''+s[end:]
start=s.index(' for(auto f:{');end=s.index(' for(int i=0;i<3;',start)
s=s[:start]+''' for(auto fun:{baseline,candidate}){int regs=0,shared=0,local=0;PCHECK(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,fun));PCHECK(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fun));PCHECK(hipFuncGetAttribute(&local,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fun));printf("RESOURCE module %s regs%d shared%d local%d\\n",fun==baseline?"baseline":"candidate",regs,shared,local);}
'''+s[end:]
(out/'host.cpp').write_text(s)
# Reuse original compile definitions/includes and optimization flags, but use
# hipcc's documented code-object mode for the one small candidate source.
cmd=old['compile'];flags=[];i=1
while i<len(cmd):
 x=cmd[i]
 if x in ['-o','-c']:i+=2;continue
 if x.startswith('-MD') or x.startswith('-MT') or x.startswith('-MF'):
  if x in ['-MT','-MF']:i+=2
  else:i+=1
  continue
 flags.append(x);i+=1
candidate=['/opt/rocm/bin/hipcc',*flags,'--genco',str(out/'candidate.cu'),'-o',str(out/'candidate.hsaco')]
# Host links unchanged CPU quant implementation from frozen GGML base DSO.
incs=[x for x in flags if x.startswith(('-I','-D'))]
host=['/opt/rocm/bin/hipcc','-O3','-std=c++17',*incs,str(out/'host.cpp'),'-L'+str(out),'-l:libggml-base.so.0','-Wl,-rpath,'+str(out),'-o',str(out/'control')]
plan={'status':'SOURCE PREPARED ONLY: split compile/module-launch equivalence still requires qualification','baseline_hsaco_sha256':sha(out/'baseline.hsaco'),'qualified_original_hsaco_sha256':sha(f/'kernel.hsaco'),'candidate_source_sha256':sha(out/'candidate.cu'),'host_source_sha256':sha(out/'host.cpp'),'candidate_compile':candidate,'host_compile_link':host,'cwd':old['cwd'],'scope':old['scope'],'qualification':['Compare baseline .text SHA against qualified frozen object (identical copied file).','Candidate resource/ISA gate; module symbol/argument ABI inspection.','All N97/64/128 full-word/FP64/status checks before timing; module-launch baseline results must match original qualified fixture.','Do not attribute module launch overhead or changed compiler flags to algorithm performance.']};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out/'plan.json')
