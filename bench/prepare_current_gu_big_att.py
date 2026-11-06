#!/usr/bin/env python3
"""Generate one HOST-ONLY production GU ATT derivative; never build/run implicitly."""
import argparse, hashlib, json, os, pathlib, re, subprocess
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
old=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-qualification-v1';out=a.output.resolve();out.mkdir(exist_ok=False)
sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
plan=json.loads((old/'plan.json').read_text());source=(old/'fixture.cpp').read_text();assert sha(old/'fixture.cpp')==plan['fixture_sha256']
graph=pathlib.Path(re.search(r'#include "([^"]*deepseek4_graph.cpp)"',source)[1]);assert sha(graph)==plan['graph_source_sha256']
lib=old/'candidate';dso=lib/'libggml-hip.so.0';assert sha(dso)=='d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3'
for f,h in plan['libraries'].items():assert sha(f)==h,f
for f,h in plan['archives'].items():assert sha(f)==h,f
# Source is a CPU-only graph-including fixture. Its linked device library stays frozen.
def once(s,x,y):assert s.count(x)==1,x[:100];return s.replace(x,y)
source=once(source,'int main(int argc,char**argv)try{',r'''
// Own captured argument buffers and all graphs until after the targeted launches.
struct RetainedGUGraph {
 hipStream_t stream=nullptr;hipGraph_t full=nullptr,one=nullptr;
 hipGraphExec_t full_exec=nullptr,one_exec=nullptr;hipKernelNodeParams params{};size_t count=0;
 ~RetainedGUGraph(){
  if(stream)hipStreamSynchronize(stream);
  if(one_exec)hipGraphExecDestroy(one_exec);if(one)hipGraphDestroy(one);
  if(full_exec)hipGraphExecDestroy(full_exec);if(full)hipGraphDestroy(full);
 }
};
struct RestoreGUDescriptors {
 hipStream_t stream;void*device;const std::vector<uint32_t>&saved;bool changed=false;
 void restore(){if(changed){HC(hipMemcpyAsync(device,saved.data(),saved.size()*4,hipMemcpyHostToDevice,stream));HC(hipStreamSynchronize(stream));changed=false;}}
 ~RestoreGUDescriptors(){if(changed){hipMemcpyAsync(device,saved.data(),saved.size()*4,hipMemcpyHostToDevice,stream);hipStreamSynchronize(stream);}}
};
int main(int argc,char**argv)try{''')
source=once(source,'HC(hipStreamEndCapture(sa,&graph));','HC(hipStreamEndCapture(sa,&graph));gu_capture.full=graph;')
source=once(source,'HC(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));','HC(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));gu_capture.full_exec=executable;')
source=once(source,'  if(!record){','  RetainedGUGraph gu_capture;gu_capture.stream=sa;\n  if(!record){')
needle='const char*name=hipKernelNameRefByPtr(params.func,sa);if(name&&'
replacement=r'''const char*name=hipKernelNameRefByPtr(params.func,sa);
    if(name&&(std::string(name).find("mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>")!=std::string::npos||std::string(name).find("mmb_iq2_selector_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1")!=std::string::npos)){
     gu_capture.params=params;++gu_capture.count;
     printf("GU_CAPTURE_NODE name%s grid%u,%u,%u block%u,%u,%u shared%u\\n",name,params.gridDim.x,params.gridDim.y,params.gridDim.z,params.blockDim.x,params.blockDim.y,params.blockDim.z,unsigned(params.sharedMemBytes));
    }
    if(name&&'''.replace(chr(92)*2+'n',chr(92)+'n')
source=once(source,needle,replacement)
source=once(source,'   selector_guard_checks(selector_fn,sa);HC(hipGraphExecDestroy(executable));HC(hipGraphDestroy(graph));puts("CAPTURE graph_and_exec_destroyed_before_owner_retirement1");',r'''   selector_guard_checks(selector_fn,sa);
   need(gu_capture.count==1&&gu_capture.params.func&&gu_capture.params.kernelParams&&!gu_capture.params.extra,"exactly one ordinary GUBIG node with owned kernelParams");
   const auto &qp=gu_capture.params;
   need(qp.gridDim.x==18&&qp.gridDim.y==769&&qp.gridDim.z==1&&qp.blockDim.x==256&&qp.blockDim.y==1&&qp.blockDim.z==1&&qp.sharedMemBytes==0,"current GUBIG production geometry");
   gu_capture.full=graph;gu_capture.full_exec=executable;
   puts("CAPTURE original_graph_and_argument_storage_retained1");''')
needle='  execute(1,true);validate();puts("POST_QUALIFICATION candidate_poisoned_exact1");'
hook=r'''
  const char*gu_att=std::getenv("DS41_CURRENT_GU_ATT");
  if(gu_att&&std::string(gu_att)=="1"){
   need(!record&&gu_capture.full&&gu_capture.full_exec&&gu_capture.count==1,"profile requires qualified candidate and live captured argument owners");
   auto &params=gu_capture.params;
   auto captured_pointer=[&](int i){need(params.kernelParams[i],"live captured argument storage");void *value=nullptr;std::memcpy(&value,params.kernelParams[i],sizeof(value));return value;};
   auto captured_int=[&](int i){need(params.kernelParams[i],"live captured scalar argument");int value=0;std::memcpy(&value,params.kernelParams[i],sizeof(value));return value;};
   need(captured_pointer(0)==nullptr&&captured_pointer(1)==nullptr&&captured_pointer(5)==workspace+layout.compact_input&&captured_pointer(7)==workspace+layout.hidden,"actual GU input/output buffers");
   need(captured_pointer(9)==workspace+layout.ids_src&&captured_pointer(10)==workspace+layout.ids_dst&&captured_pointer(11)==workspace+layout.bounds&&captured_pointer(12)==workspace+layout.desc_big,"actual GU metadata buffers");
   need(captured_pointer(16)==ffn.packed.producer->src[4]->data&&captured_int(13)==I&&captured_int(14)==D,"actual GU dimensions and active formats");
   bool output_f32=true;std::memcpy(&output_f32,params.kernelParams[8],sizeof(output_f32));need(!output_f32,"actual GU BF16 hidden output contract");
   puts("GU_CAPTURED_ARGUMENTS actual_workspace_pointers_and_shapes_valid1");
   std::vector<int32_t>bounds(E+1);std::vector<uint8_t>formats(E);
   std::vector<uint32_t>saved(layout.big_tiles),filtered(layout.big_tiles,UINT32_MAX);
   auto*desc=workspace+layout.desc_big;
   HC(hipMemcpyAsync(bounds.data(),workspace+layout.bounds,bounds.size()*4,hipMemcpyDeviceToHost,sa));
   HC(hipMemcpyAsync(formats.data(),ffn.packed.producer->src[4]->data,formats.size(),hipMemcpyDeviceToHost,sa));
   HC(hipMemcpyAsync(saved.data(),desc,saved.size()*4,hipMemcpyDeviceToHost,sa));
   HC(hipStreamSynchronize(sa));
   need(bounds[0]==0&&bounds[E]==N*R,"current routing bounds endpoint");int expert=-1,q=-1;
   for(int e=0;e<E;e++){need(bounds[e+1]>=bounds[e]&&(formats[e]==4||formats[e]==16),"actual monotone supported routing metadata");int n=bounds[e+1]-bounds[e];if(formats[e]==16&&n>q){expert=e;q=n;}}
   need(expert>=0&&q>=128,"one actual compact full128 expert required");
   const int wanted=std::min(q/128,8);std::array<bool,8>seen{};int selected=0;
   for(size_t i=0;i<saved.size();i++){
    uint32_t d=saved[i];if(d==UINT32_MAX)continue;int e=d&65535,jt=d>>16;
    need(e<E&&bounds[e+1]-bounds[e]>=65&&jt*128<bounds[e+1]-bounds[e],"valid original BIG descriptor");
    if(e==expert&&jt<wanted){need(!seen[jt]&&q-jt*128>=128,"distinct full selected descriptor");seen[jt]=true;filtered[i]=d;++selected;printf("GU_SELECTED_DESCRIPTOR index%zu expert%d jt%d q%d full_rows128\\n",i,e,jt,q);}
   }
   need(selected==wanted&&selected>0,"all bounded full expert descriptors selected");
   RestoreGUDescriptors restore{sa,desc,saved};restore.changed=true;
   HC(hipMemcpyAsync(desc,filtered.data(),filtered.size()*4,hipMemcpyHostToDevice,sa));HC(hipStreamSynchronize(sa));
   // HIP copies node arguments here; original graph still owns getter-returned buffers.
   HC(hipGraphCreate(&gu_capture.one,0));hipGraphNode_t node=nullptr;
   HC(hipGraphAddKernelNode(&node,gu_capture.one,nullptr,0,&gu_capture.params));
   HC(hipGraphInstantiate(&gu_capture.one_exec,gu_capture.one,nullptr,nullptr,0));
   printf("GU_PROFILE_SETUP expert%d q%d selected_descriptors%d real_CTAs%d descriptor_capacity%zu stream%p preexisting_GU_launches_expected16\\n",expert,q,selected,18*selected,saved.size(),(void*)sa);
   for(int pass=0;pass<2;pass++){printf("GU_PROFILE_LAUNCH pass%d role%s expected_matching_ordinal%d\\n",pass,pass?"selected":"warm",17+pass);HC(hipGraphLaunch(gu_capture.one_exec,sa));HC(hipStreamSynchronize(sa));}
   restore.restore();validate();puts("GU_PROFILE_RESTORED full_hidden_routed_outputs_descriptors_bitexact1");
   // Graphs/execs and params retire BEFORE ffn/weights/metadata owners.
   HC(hipGraphExecDestroy(gu_capture.one_exec));gu_capture.one_exec=nullptr;
   HC(hipGraphDestroy(gu_capture.one));gu_capture.one=nullptr;
  }
  if(gu_capture.full_exec){HC(hipGraphExecDestroy(gu_capture.full_exec));gu_capture.full_exec=nullptr;}
  if(gu_capture.full){HC(hipGraphDestroy(gu_capture.full));gu_capture.full=nullptr;}
  puts("CAPTURE graph_and_exec_destroyed_before_owner_retirement1");
'''.replace(chr(92)*2+'n',chr(92)+'n')
source=once(source,needle,needle+hook)
assert '__global__' not in source and 'hipMemcpyAsync(desc,filtered.data()' in source and 'restore.restore();validate()' in source
(out/'fixture.cpp').write_text(source)
compile=[v.replace(str(old/'fixture.cpp'),str(out/'fixture.cpp')).replace(str(old/'fixture.o'),str(out/'fixture.o')) for v in plan['compile']]
link=[v.replace(str(old/'fixture.o'),str(out/'fixture.o')).replace(str(old/'check-selector-ffn'),str(out/'check-current-gu')).replace(str(old/'link.map'),str(out/'link.map')) for v in plan['link']]
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';provider=pathlib.Path.home()/'.cache/ds41-runs/iq2-gu-att/provider';root=pathlib.Path(__file__).resolve().parents[1]
env={'LD_LIBRARY_PATH':f'{lib}:{provider}:{pathlib.Path.home()}/.cache/ds41-runs/prefill-gu-counters/provider:{sdk}/lib:/opt/rocm/lib','DS41_SELECTOR_REFERENCE':str(old/'run-v1/canonical-full-reference.bin'),'DS41_CURRENT_GU_ATT':'1'}
args=[str(out/'check-current-gu'),'--run',str(pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads')]
prof=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-shader-engine-mask','1','--att-buffer-size','67108864','--kernel-include-regex','mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>','--kernel-iteration-range','18','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'capture'),'--output-file','current-gu-big','--',*args]
result={'scope':'source generation only; host-only compile permitted separately; NO GPU','original_fixture_sha256':plan['fixture_sha256'],'fixture_sha256':sha(out/'fixture.cpp'),'compile':compile,'link':link,'environment':env,'unset_environment':['DS41_SELECTOR_RECORD'],'GPU_argv_after_approval':args,'profile_argv_after_approval':prof,'pins':{**plan['libraries'],**plan['archives']},'current_deviceobject_sha256':'c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420','expected_ordinal_is_not_trace_verified':18,'preparation_CPU_assertions':'original source/library/archivepins; exact eachhostreplacement; noGPUkerneldecl; retainedgrapharguments; backend-stream async metadata upload+restore+fences; fulloracles unchanged','GPU_executed':False}
(out/'plan.json').write_text(json.dumps(result,indent=2)+'\n');print(out/'plan.json',flush=True)
