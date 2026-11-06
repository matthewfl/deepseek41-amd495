#!/usr/bin/env python3
"""Host-only alias/distinct canonical fusedGU control; never compiles/runs GPU."""
import argparse,pathlib,json,shutil,hashlib
p=argparse.ArgumentParser();p.add_argument('--qualified',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();r=a.output.resolve();r.mkdir(parents=True,exist_ok=True);f=a.qualified.resolve();old=json.loads((f/'plan.json').read_text())
for n in ['baseline.hsaco','canonical.hsaco','libggml-base.so.0']:shutil.copyfile(f/n,r/n)
s=(f/'host.cpp').read_text();s=s.replace('hipModule_t bm,cm,fm;hipFunction_t baseline,candidate,fused,post;','hipModule_t bm,fm;hipFunction_t baseline,fused;')
s='\n'.join(l for l in s.splitlines() if 'hipModuleLoad(&cm,' not in l and 'hipModuleGetFunction(&candidate,' not in l)
s=s.replace(str(f/'baseline.hsaco'),str(r/'baseline.hsaco')).replace(str(f/'canonical.hsaco'),str(r/'canonical.hsaco'))
s=s.replace('PCHECK(hipModuleGetFunction(&post,cm,"single_projection_post"));','')
s=s.replace(' PCHECK(hipModuleGetFunction(&baseline,bm,',f' PCHECK(hipModuleLoad(&bm,"{r}/baseline.hsaco"));\n PCHECK(hipModuleGetFunction(&baseline,bm,')
needle=' std::vector<uint16_t> hx';s=s.replace(needle,''' // Identical encoded G/U values in every independent expert tile; G differs from U.
 const size_t tilebytes=qbytes/E;for(auto*q:{&hg,&hu})for(int e=1;e<E;e++)memcpy(q->data()+size_t(e)*tilebytes,q->data(),tilebytes);
 for(auto*q:{&hg,&hu})for(int e=0;e<E;e++)if(memcmp(q->data(),q->data()+size_t(e)*tilebytes,tilebytes))throw std::runtime_error("identical payload contract");
'''+needle)
s=s.replace('ProbeBuffer bh(words*2)', 'ProbeBuffer distinct(2*E*8),alias(2*E*8),bh(words*2)')
start=s.index(' auto project=');end=s.index(' auto check_status=',start)
s=s[:start]+''' std::vector<uint64_t> dp(2*E),ap(2*E);for(int e=0;e<E;e++){dp[e]=uint64_t(g.p)+size_t(e)*tilebytes;dp[E+e]=uint64_t(u.p)+size_t(e)*tilebytes;ap[e]=uint64_t(g.p);ap[E+e]=uint64_t(u.p);}PCHECK(hipMemcpy(distinct.p,dp.data(),dp.size()*8,hipMemcpyHostToDevice));PCHECK(hipMemcpy(alias.p,ap.data(),ap.size()*8,hipMemcpyHostToDevice));
 printf("ADDRESS_SET N%d distinct_weight_bytes%zu alias_weight_bytes%zu X_bytes%zu same_value_tiles%d same_pointer_table_branch1 same_timed_output_owner1\\n",N,qbytes*2,tilebytes*2,hx.size()*2,E);
 auto raw=[&](void*og,void*ou){void*gp=g.p,*up=u.p,*xp=x.p,*ip=dids.p;int nc=N,ar=M;void*args[]={&gp,&up,&xp,&ip,&og,&ou,&nc,&ar};PCHECK(hipModuleLaunchKernel(baseline,E,1,1,256,1,1,0,nullptr,args,nullptr));};
 auto fusedrun=[&](bool aliased,void*output){void*gp=g.p,*up=u.p,*nullp=nullptr,*xp=x.p,*hp=output,*src=dids.p,*dst=map.p,*bb=dbounds.p,*de=ddesc.p;void*gt=aliased?alias.p:distinct.p;void*ut=(uint64_t*)gt+E;size_t eb=tilebytes;bool sf=false;int mm=M,kk=K;float limit=10.f;void*args[]={&gp,&up,&gt,&ut,&eb,&xp,&nullp,&hp,&sf,&src,&dst,&bb,&de,&mm,&kk,&limit,&nullp};PCHECK(hipModuleLaunchKernel(fused,1,E,1,256,1,1,0,nullptr,args,nullptr));};
 bool primary=false;auto base=[&]{if(primary)fusedrun(false,bh.p);else raw(bg.p,bu.p);};auto next=[&]{if(primary)fusedrun(true,bh.p);else raw(cg.p,cu.p);};
'''+s[end:]
s=s.replace('primary=true;base();next();','primary=true;fusedrun(false,bh.p);fusedrun(true,ch.p);')
s=s.replace('canonical_fused_BF16_vs_two_projection_plus_post1','canonical_fused_BF16_distinct_vs_alias1')
start=s.index(' for(auto fun:{');end=s.index(' for(int i=0;i<3;',start)
s=s[:start]+''' {int regs=0,shared=0,local=0;PCHECK(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,fused));PCHECK(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fused));PCHECK(hipFuncGetAttribute(&local,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fused));printf("RESOURCE SAME canonical regs%d shared%d local%d\\n",regs,shared,local);}
'''+s[end:]
s=s.replace('int(150/bm)+1','int(175/bm)+1').replace('int(150/nm)+1','int(175/nm)+1').replace('PRIMARY_canonical_fused_BF16_vs_two_F32_projections_plus_post1','PRIMARY_SAME_canonical_fused_BF16_distinct_vs_alias1')
(r/'host.cpp').write_text(s);cmd=old['host_compile_link'];cmd=[x.replace(str(f),str(r)) for x in cmd];plan={'status':'host-onlysourceprepared','host_compile_link':cmd,'cwd':old['cwd'],'host_sha256':hashlib.sha256(s.encode()).hexdigest(),'baseline_hsaco_sha256':hashlib.sha256((r/'baseline.hsaco').read_bytes()).hexdigest(),'canonical_hsaco_sha256':hashlib.sha256((r/'canonical.hsaco').read_bytes()).hexdigest(),'scope':'samekernel/math/grid/inputvalues/weightvalues/outputowner;pointertablesalias337920Bvs86507520Bdistinct;notproductionaliasing'};(r/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(r/'plan.json')
