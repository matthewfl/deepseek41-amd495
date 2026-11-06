#!/usr/bin/env python3
"""Prepare fair host for an existing module-control artifact; no build/GPU.
Requires prior prepare_async_ring_module_control.py with single-projection CU.
"""
from pathlib import Path
import json,subprocess,shutil,hashlib
import argparse
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--canonical-hsaco',type=Path,required=True);a=p.parse_args();r=a.output.resolve();s=(r/'host.cpp').read_text();shutil.copyfile(a.canonical_hsaco,r/'canonical.hsaco');nm=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-nm',str(r/'canonical.hsaco')],text=True);name=None
for l in nm.splitlines():
 z=l.split()
 if len(z)==3 and z[1]=='T' and 'mmb_routed_glu' in z[2]:
  dm=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-cxxfilt',z[2]],text=True)
  if 'mmb_routed_glu_kernel<128, 128, 32, 64, 48, true>' in dm:name=z[2];break
assert name
s=s.replace('hipModule_t bm,cm;hipFunction_t baseline,candidate;','hipModule_t bm,cm,fm;hipFunction_t baseline,candidate,fused,post;')
s=s.replace('"compact_gu_async_weight_ring_probe"','"single_projection_ring"')
needle=' PCHECK(hipModuleGetFunction(&candidate,cm,"single_projection_ring"));'
s=s.replace(needle,needle+f'\n PCHECK(hipModuleLoad(&fm,"{r}/canonical.hsaco"));PCHECK(hipModuleGetFunction(&fused,fm,"{name}"));PCHECK(hipModuleGetFunction(&post,cm,"single_projection_post"));')
s=s.replace('ProbeBuffer protocol(E*4),g(qbytes)', 'ProbeBuffer bh(words*2),ch(words*2),map(E*N*4),dbounds((E+1)*4),ddesc(E*4),protocol(E*4),g(qbytes)')
needle=' auto launch=[&](bool cand)'
start=s.index(needle);end=s.index(' auto check_status=',start)
s=s[:start]+''' std::vector<int> identity(E*N),bounds(E+1);std::vector<unsigned> desc(E);for(int e=0;e<E;e++){bounds[e]=e*N;desc[e]=e;for(int n=0;n<N;n++)identity[e*N+n]=e*N+n;}bounds[E]=E*N;
 PCHECK(hipMemcpy(map.p,identity.data(),E*N*4,hipMemcpyHostToDevice));PCHECK(hipMemcpy(dbounds.p,bounds.data(),(E+1)*4,hipMemcpyHostToDevice));PCHECK(hipMemcpy(ddesc.p,desc.data(),E*4,hipMemcpyHostToDevice));
 auto project=[&](void*weight,void*output){void*gp=weight,*up=u.p,*xp=x.p,*ip=dids.p,*og=output,*ou=output,*sp=protocol.p;int nc=N,ar=M;void*args[]={&gp,&up,&xp,&ip,&og,&ou,&nc,&ar,&sp};PCHECK(hipModuleLaunchKernel(candidate,E,1,1,512,1,1,0,nullptr,args,nullptr));};
 auto rawbase=[&]{void*gp=g.p,*up=u.p,*xp=x.p,*ip=dids.p,*og=bg.p,*ou=bu.p;int nc=N,ar=M;void*args[]={&gp,&up,&xp,&ip,&og,&ou,&nc,&ar};PCHECK(hipModuleLaunchKernel(baseline,E,1,1,256,1,1,0,nullptr,args,nullptr));};
 auto fusedbase=[&]{void*gp=g.p,*up=u.p,*nullp=nullptr,*xp=x.p,*hp=bh.p,*src=dids.p,*dst=map.p,*bb=dbounds.p,*de=ddesc.p;size_t eb=qbytes/E;bool sf=false;int mm=M,kk=K;float limit=10.f;void*args[]={&gp,&up,&nullp,&nullp,&eb,&xp,&nullp,&hp,&sf,&src,&dst,&bb,&de,&mm,&kk,&limit,&nullp};PCHECK(hipModuleLaunchKernel(fused,1,E,1,256,1,1,0,nullptr,args,nullptr));};
 auto finish=[&]{void*gp=cg.p,*up=cu.p,*hp=ch.p;int nn=N,ee=E;void*args[]={&gp,&up,&hp,&nn,&ee};PCHECK(hipModuleLaunchKernel(post,(E*N*M+255)/256,1,1,256,1,1,0,nullptr,args,nullptr));};
 bool primary=false;auto base=[&]{if(primary)fusedbase();else rawbase();};auto next=[&]{project(g.p,cg.p);project(u.p,cu.p);if(primary)finish();};
'''+s[end:]
needle=' if(N!=128)continue;'
s=s.replace(needle,''' primary=true;base();next();PCHECK(hipDeviceSynchronize());check_status();std::vector<uint16_t> hb(E*N*M),hc(hb.size());PCHECK(hipMemcpy(hb.data(),bh.p,hb.size()*2,hipMemcpyDeviceToHost));PCHECK(hipMemcpy(hc.data(),ch.p,hc.size()*2,hipMemcpyDeviceToHost));size_t badhidden=0;for(size_t i=0;i<hb.size();i++)badhidden+=hb[i]!=hc[i];printf("HIDDEN N%d words%zu mismatches%zu canonical_fused_BF16_vs_two_projection_plus_post1\\n",N,hb.size(),badhidden);if(badhidden)throw std::runtime_error("canonical hidden mismatch");
 if(N!=128)continue;''')
s=s.replace('rawGU_same_F32_contract1 not_full_FFN_or_TPS1','PRIMARY_canonical_fused_BF16_vs_two_F32_projections_plus_post1 not_full_FFN_or_TPS1')
(r/'host.cpp').write_text(s);d=json.loads((r/'plan.json').read_text());d['host_source_sha256']=hashlib.sha256(s.encode()).hexdigest();d['canonical_hsaco_sha256']=hashlib.sha256((r/'canonical.hsaco').read_bytes()).hexdigest();d['canonical_symbol']=name;d['primary_scope']='actualcanonicalfusedGU BF16hidden vs twoF32projectionmaterializations+post;rawG/Udiagnosticonly';(r/'plan.json').write_text(json.dumps(d,indent=2)+'\n')
