#!/usr/bin/env python3
"""Host-only actual-backend eager/capture/guards qualification; NO GPU launch."""
from pathlib import Path
import json,hashlib,shutil,subprocess,fcntl,os
repo=Path(__file__).resolve().parents[1];root=Path('/home/llm-server/ds41-adaptive-runtime');build=root/'build/server';cache=Path.home()/'.cache/ds41-runs';old=cache/'selector-cachedscale-ffn-v1';out=cache/'iq2-selector-production-qualification-v1';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for label in ['baseline','candidate']:
 d=out/label;d.mkdir()
 for name in ['libggml.so.0.9.11','libggml-base.so.0.9.11','libggml-cpu.so.0.9.11']:shutil.copyfile(build/'runtime/deps/llama.cpp/ggml/src'/name,d/(name.split('.0.9.11')[0]+'.0'))
 src=cache/'iq2-selector-production-integration-v1/libggml-hip.so.0' if label=='candidate' else build/'runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11';shutil.copyfile(src,d/'libggml-hip.so.0')
h=(old/'fixture.cpp').read_text().replace('/home/llm-server/ds41-ffn-parity-base/runtime/src/deepseek4/deepseek4_graph.cpp',str(repo/'runtime/src/deepseek4/deepseek4_graph.cpp'))
a=h.index('    using Configure =');b=h.index('    hipEvent_t start',a);h=h[:a]+h[b:];a=h.index('        configure =');b=h.index('        HC(hipEventCreate',a);h=h[:a]+h[b:];h=h.replace('void mode(int value) { need(configure(value), "selector mode"); }','void mode(int) {}').replace('        if (configure) configure(0);\n','')
a=h.index('  auto resources=(void(*)())');b=h.index('\n  auto execute=',a);h=h[:a]+'  puts("SCOPE actualproductionbackend no_configure_API eager_crossprocess_reference capture_replay guards");'+h[b:]
# Insert guard function before main, with exact canonical missing-pointer qNaN contract.
guards=r'''
static void selector_guard_checks(void *fn,hipStream_t stream){
 struct Dev{void*p=nullptr;size_t n;Dev(size_t n):n(n){HC(hipMalloc(&p,n));}~Dev(){hipFree(p);}};
 {constexpr int GM=2304,GK=5120,GN=128;const size_t count=size_t(GM)*GN;
 Dev out(count*4),hidden(count*2),tables(16),dest(GN*4),bounds(8),desc(4),formats(1);
 std::vector<int>hd(GN);std::iota(hd.begin(),hd.end(),0);int hb[2]={0,GN};HC(hipMemcpy(dest.p,hd.data(),GN*4,hipMemcpyHostToDevice));HC(hipMemcpy(bounds.p,hb,8,hipMemcpyHostToDevice));
 for(int which=0;which<5;which++)for(bool sf:{true,false}){
  uint64_t ht[2]={which==3?0u:1u,which==4?0u:1u};if(which==2)ht[0]=ht[1]=0;uint32_t ds=which==0?UINT32_MAX:0;uint8_t format=which==1?4:16;
  HC(hipMemcpy(tables.p,ht,16,hipMemcpyHostToDevice));HC(hipMemcpy(desc.p,&ds,4,hipMemcpyHostToDevice));HC(hipMemcpy(formats.p,&format,1,hipMemcpyHostToDevice));HC(hipMemsetAsync(out.p,0xa5,count*4,stream));HC(hipMemsetAsync(hidden.p,0xa5,count*2,stream));
  const uint8_t *wg=nullptr,*wu=nullptr,*fmt=(uint8_t*)formats.p;const void*const*gp=(const void*const*)tables.p;const void*const*up=(const void*const*)((uint8_t*)tables.p+8);size_t eb=0;const uint16_t*x=nullptr;float*d=(float*)out.p;uint16_t*dh=(uint16_t*)hidden.p;const int32_t*src=nullptr,*dst=(int32_t*)dest.p,*b=(int32_t*)bounds.p;const uint32_t*de=(uint32_t*)desc.p;int m=GM,k=GK;float limit=10;
  void*args[]={&wg,&wu,&gp,&up,&eb,&x,&d,&dh,&sf,&src,&dst,&b,&de,&m,&k,&limit,&fmt};HC(hipLaunchKernel(fn,dim3(1),dim3(256),args,0,stream));HC(hipStreamSynchronize(stream));
  std::vector<uint32_t>f(count);std::vector<uint16_t>v(count);HC(hipMemcpy(f.data(),out.p,count*4,hipMemcpyDeviceToHost));HC(hipMemcpy(v.data(),hidden.p,count*2,hipMemcpyDeviceToHost));
  for(size_t i=0;i<count;i++){bool missing=which>=2&&i%GM<128;need(f[i]==(missing&&sf?0x7fc00000u:0xa5a5a5a5u),"guard F32 canonical qNaN/untouched contract");need(v[i]==(missing?0x7fc0u:0xa5a5u),"guard BF16 canonical qNaN/untouched contract");}
  printf("GUARD case%d store_f32%d full_exact1\n",which,int(sf));
 }
 }puts("GUARD explicit_test_allocations_freed1 cases10");
}
'''
h=h.replace('int main(int argc,char**argv)try{',guards+'\nint main(int argc,char**argv)try{')
needle='  auto validate=[&]';idx=h.index(needle);external=r'''
  const char*reference_path=getenv("DS41_SELECTOR_REFERENCE");need(reference_path,"external canonical reference path");bool record=getenv("DS41_SELECTOR_RECORD")&&std::string(getenv("DS41_SELECTOR_RECORD"))=="1";
  auto external=[&]{std::ofstream output;std::ifstream input;if(record)output.open(reference_path,std::ios::binary);else input.open(reference_path,std::ios::binary);need(record?bool(output):bool(input),"canonical reference file");size_t bytes=0;
   auto transfer=[&](const void*data,size_t n){uint64_t size=n;if(record){output.write((const char*)&size,8);output.write((const char*)data,n);}else{uint64_t expected;input.read((char*)&expected,8);need(expected==n,"canonical reference record size");for(size_t off=0;off<n;off+=scratch.bytes){size_t take=std::min(scratch.bytes,n-off);input.read((char*)scratch.data(),take);need(bool(input)&&!memcmp(scratch.data(),(const char*)data+off,take),"external canonical complete bytes");}}bytes+=n;};
   for(auto&r:refs)transfer(r.second->data(),r.second->bytes);for(auto&r:scratchrefs)transfer(r.bytes.data(),r.bytes.size());if(record){output.flush();need(bool(output),"canonical full reference write");}else need(input.peek()==EOF,"canonical reference entire file consumed");printf("EXTERNAL_REFERENCE record%d full_bytes%zu exact1\n",int(record),bytes);
  };external();
''';h=h[:idx]+external+h[idx:]
a=h.index('  for(int mode:{0,1})execute(mode,false);');b=h.index('  for(int s=0;s<S;s++){std::vector<float>row',a)
capture=r'''
  if(!record){
   ffn.reset();HC(hipStreamSynchronize(sa));hipGraph_t graph=nullptr;hipGraphExec_t executable=nullptr;
   HC(hipStreamBeginCapture(sa,hipStreamCaptureModeThreadLocal));need(ggml_backend_graph_compute_async(ba,ffn.g)==GGML_STATUS_SUCCESS,"actual production fullFFN capture enqueue");HC(hipStreamEndCapture(sa,&graph));
   size_t n=0;HC(hipGraphGetNodes(graph,nullptr,&n));std::vector<hipGraphNode_t>nodes(n);HC(hipGraphGetNodes(graph,nodes.data(),&n));void*selector_fn=nullptr;size_t selectors=0;
   for(auto node:nodes){hipGraphNodeType type;HC(hipGraphNodeGetType(node,&type));if(type!=hipGraphNodeTypeKernel)continue;hipKernelNodeParams params{};HC(hipGraphKernelNodeGetParams(node,&params));const char*name=hipKernelNameRefByPtr(params.func,sa);if(name&&std::string(name).find("mmb_iq2_selector_routed_glu_kernel")!=std::string::npos){selector_fn=params.func;selectors++;printf("CAPTURE_NEW_KERNEL name%s func%p grid%u,%u block%u\n",name,params.func,params.gridDim.x,params.gridDim.y,params.blockDim.x);}}
   need(selectors==1&&selector_fn,"exactly one actual integrated BIG kernel capture node");HC(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
   for(int replay=0;replay<2;replay++){ffn.reset();HC(hipMemsetAsync(workspace+layout.hidden,0xa5,size_t(N)*R*I*2,sa));HC(hipMemsetAsync(workspace+layout.routed,0xa5,size_t(N)*R*D*4,sa));HC(hipGraphLaunch(executable,sa));HC(hipStreamSynchronize(sa));validate();printf("CAPTURE_REPLAY index%d full_exact1 journals_owners1\n",replay);}
   selector_guard_checks(selector_fn,sa);HC(hipGraphExecDestroy(executable));HC(hipGraphDestroy(graph));puts("CAPTURE graph_and_exec_destroyed_before_owner_retirement1");
  }
  execute(1,true);validate();puts("POST_QUALIFICATION candidate_poisoned_exact1");
''';h=h[:a]+capture+h[b:];h=h.replace('PASS full_FFN_selector_BIG_modes01_outputs_hidden_routed_journals_immutable_refund','PASS integrated_selector_backend_full_outputs_capture_guards_immutable_refund');(out/'fixture.cpp').write_text(h)
cmd=[v.replace(str(old),str(out)).replace('/home/llm-server/ds41-ffn-parity-base',str(repo)) for v in p['commands']['host_compile']];link=[v.replace(str(old),str(out)) for v in p['commands']['host_link']];link=[v.replace(str(out/'runtime'),str(out/'candidate')) for v in link]
for i,v in enumerate(link):
 if v.endswith('.a') and Path(v).name!='libpthread.a':
  actual=build/('runtime/libluce_common.a' if Path(v).name=='libluce_common.a' else Path(v).name);assert actual.is_file();link[i]=str(actual)
manifest={'compile':cmd,'link':link,'fixture_sha256':sha(out/'fixture.cpp'),'graph_source_sha256':sha(repo/'runtime/src/deepseek4/deepseek4_graph.cpp'),'libraries':{str(f):sha(f) for arm in ['baseline','candidate'] for f in (out/arm).iterdir()},'archives':{v:sha(v) for v in link if v.endswith('.a')},'GPU_executed':False};(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n');print('HOSTONLY artifact',out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w') as log:
  subprocess.run(cmd,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));subprocess.run(link,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
manifest['binary_sha256']=sha(out/'check-selector-ffn');(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n');print('HOST linkterminal0; NO GPU',flush=True)
