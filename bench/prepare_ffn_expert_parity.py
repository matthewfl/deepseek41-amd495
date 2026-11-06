#!/usr/bin/env python3
"""ONE private full-FFN parity control; prepare/build only, never runs GPU."""
import argparse,fcntl,hashlib,json,os,pathlib,re,shlex,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('--compile',action='store_true');a=p.parse_args();repo=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');base=pathlib.Path('/home/llm-server/ds41-ffn-parity-base');build=main/'build/server';old=pathlib.Path.home()/'.cache/ds41-runs/ffn-current-fused64-overlap';out=pathlib.Path.home()/'.cache/ds41-runs/ffn-expert-parity-v1';out.mkdir(exist_ok=True);rt=out/'runtime';rt.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
assert subprocess.check_output(['git','-C',str(base),'rev-parse','HEAD'],text=True).strip().startswith('bfbfe642')
assert subprocess.check_output(['git','-C',str(base),'diff','--','runtime'],text=True)==''
oldplan=json.loads((old/'plan.json').read_text());frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime')
for name,h in oldplan['runtime_receipt']['files'].items():assert sha(frozen/name)==h
for name in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0']:shutil.copyfile(frozen/name,rt/name)
original=base/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';text=original.read_text();copies=[]
for anchor,name,new in [('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16 = false>','mmb_routed_kernel','mmb_parity_routed_kernel'),('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>','mmb_routed_glu_kernel','mmb_parity_routed_glu_kernel')]:
 b=text.index(anchor);e=text.index('\ntemplate <',b+10);h=text[b:e].replace(name,new,1);assert h.count('const uint8_t *formats = nullptr) {')==1;h=h.replace('const uint8_t *formats = nullptr) {','const uint8_t *formats, const int group) {');h=h.replace('    if (formats && formats[e] != 16) return;','    if ((e & 1) != group) return; // before pointers, invalid helper and all stores\n    if (formats && formats[e] != 16) return;');copies.append(h)
control='''
struct ParityControl { int mode=0; hipStream_t child=nullptr; hipEvent_t ready=nullptr, done=nullptr; };
static thread_local ParityControl parity_control; // borrows fixture-owned handles, no tensor owner
extern "C" bool ds41_parity_configure(int mode,hipStream_t child,hipEvent_t ready,hipEvent_t done){
 if(mode<0||mode>2||(mode && (!child||!ready||!done)))return false;
 parity_control={mode,child,ready,done};return true;
}
extern "C" void ds41_parity_resources(){
 hipFuncAttributes a{};
 auto report=[&](const void*fn,const char*name){CUDA_CHECK(hipFuncGetAttributes(&a,fn));printf("PARITY_RESOURCE %s VGPR%d LDS%zu private%zu\\n",name,a.numRegs,a.sharedSizeBytes,a.localSizeBytes);};
 report((const void*)mmb_parity_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>,"GU_BIG");
 report((const void*)mmb_parity_routed_kernel<128,128,32,64,32+GGML_TYPE_Q2_K>,"DOWN_BIG");
}
'''
# The original helpers and original serial wrappers above remain byte-for-byte source intact.
text=text.replace('#include "mmb-ds41-bulk.cuh"','\n'+'\n'.join(copies)+control+'\n#include "'+str(out/'mmb-parity-bulk.cuh')+'"')
bulk=(original.parent/'mmb-ds41-bulk.cuh').read_text();b=bulk.index('#if defined(DS41_MMB_PAIRED_BM128)',bulk.index('void ggml_cuda_op_ds41_bulk_ffn'));e=bulk.index('    ds41_bulk_combine<<<',b)
body='''
#define PARITY_NATIVE_DOWN() \\
 ds41_bulk_native_project<2,128,32,32><<<big_dim,MMB_NT,0,stream>>>(pointers,formats,native_hidden,routed,ids_dst,ids_dst,bounds,big,dim,inter,experts); \\
 ds41_bulk_native_project<2,64,16,32><<<small_dim,MMB_NT,0,stream>>>(pointers,formats,native_hidden,routed,ids_dst,ids_dst,bounds,small,dim,inter,experts)
 const dim3 paired_big((inter+127)/128,w.big_tiles),compact_big_dim((dim+127)/128,w.big_tiles),compact_small_dim((dim+127)/128,w.small_tiles);
 auto gu=[&](int group){
  mmb_parity_routed_glu_kernel<128,128,32,64,IQ2,true><<<paired_big,MMB_NT,0,stream>>>(nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,ids_src,ids_dst,bounds,big,inter,dim,limit,formats,group);
  mmb_parity_routed_glu_kernel<64,64,16,32,IQ2,true><<<small_inter,MMB_NT,0,stream>>>(nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,ids_src,ids_dst,bounds,small,inter,dim,limit,formats,group);
 };
 auto down=[&](int group,hipStream_t lane){
  mmb_parity_routed_kernel<128,128,32,64,Q2><<<compact_big_dim,MMB_NT,0,lane>>>(nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,big,dim,inter,formats,group);
  mmb_parity_routed_kernel<128,64,32,32,Q2><<<compact_small_dim,MMB_NT,0,lane>>>(nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,small,dim,inter,formats,group);
 };
 auto native_up=[&]{
  ds41_bulk_native_gate_up<128,32,32><<<big_inter,MMB_NT,0,stream>>>(pointers,formats,native,hidden,routing,ids_src,ids_dst,bounds,big,inter,dim,experts,limit);
  ds41_bulk_native_gate_up<64,16,32><<<small_inter,MMB_NT,0,stream>>>(pointers,formats,native,hidden,routing,ids_src,ids_dst,bounds,small,inter,dim,experts,limit);
  ds41_bulk_native_hidden<<<(rows*inter+255)/256,256,0,stream>>>(hidden,native_hidden,ids,formats,inter,rows,experts);
 };
 if(parity_control.mode==0){
  mmb_routed_glu_kernel<128,128,32,64,IQ2,true><<<paired_big,MMB_NT,0,stream>>>(nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,ids_src,ids_dst,bounds,big,inter,dim,limit,formats);
  mmb_routed_glu_kernel<64,64,16,32,IQ2,true><<<small_inter,MMB_NT,0,stream>>>(nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,ids_src,ids_dst,bounds,small,inter,dim,limit,formats);
  native_up();
  mmb_routed_kernel<128,128,32,64,Q2><<<compact_big_dim,MMB_NT,0,stream>>>(nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,big,dim,inter,formats);
  mmb_routed_kernel<128,64,32,32,Q2><<<compact_small_dim,MMB_NT,0,stream>>>(nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,small,dim,inter,formats);
 }else{
  const auto ctl=parity_control;
  gu(0);
  if(ctl.mode==2){
   CUDA_CHECK(hipEventRecord(ctl.ready,stream));
   CUDA_CHECK(hipStreamWaitEvent(ctl.child,ctl.ready,0));
   down(0,ctl.child);
   CUDA_CHECK(hipEventRecord(ctl.done,ctl.child));
  }else down(0,stream);
  gu(1);
  // Deliberately isolate GUodd/DownEven overlap: native remains serialized.
  if(ctl.mode==2)CUDA_CHECK(hipStreamWaitEvent(stream,ctl.done,0));
  native_up();
  down(1,stream);
 }
 PARITY_NATIVE_DOWN();
#undef PARITY_NATIVE_DOWN
'''
bulk=bulk[:b]+body+bulk[e:];(out/'mmb-parity-bulk.cuh').write_text(bulk);(out/'mmb-parity.cu').write_text(text)
# Retain exact frozen graph-helper ABI and all existing FFN/weight/oracle classes.
host=(repo/'bench/check_ffn_fused64_overlap.cpp').read_text();host=host[:host.index('struct Attn {')];host=host.replace('#include "deepseek4/deepseek4_graph.cpp"','#include "'+str(base/'runtime/src/deepseek4/deepseek4_graph.cpp')+'"')
host+=(repo/'bench/ffn_expert_parity_main.inc').read_text();(out/'fixture.cpp').write_text(host)
entries=json.loads((build/'compile_commands.json').read_text());entry=next(v for v in entries if v['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index(entry['file'])]=str(out/'mmb-parity.cu');cmd=[v.replace(str(main/'runtime'),str(base/'runtime')) for v in cmd];cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd+=['-I'+str(original.parent),'-save-temps=obj']
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'],text=True).splitlines()[-1];link=shlex.split(line);link=link[2:link.index('&&',2)] if link[:2]==[':','&&'] else link;objects=[]
for i,v in enumerate(link):
 if v.endswith('/mmb.cu.o'):link[i]=str(out/'mmb.o')
 elif v.endswith('.o'):objects.append({'path':str(build/v),'sha256':sha(build/v)})
 elif 'libggml-base.so' in v:link[i]=str(rt/'libggml-base.so.0')
link[link.index('-o')+1]=str(rt/'libggml-hip.so.0')
hcmd=[v.replace('/home/llm-server/ds41-ffn-attention-overlap/runtime',str(base/'runtime')) for v in oldplan['compile']];hcmd[hcmd.index('-o')+1]=str(out/'fixture.o');hcmd[hcmd.index('-c')+1]=str(out/'fixture.cpp') if hcmd[hcmd.index('-c')+1].endswith('.cpp') else hcmd[hcmd.index('-c')+1]
for i,v in enumerate(hcmd):
 if v.endswith('/bench/check_ffn_fused64_overlap.cpp'):hcmd[i]=str(out/'fixture.cpp')
oldlines=(old/'compile.sh').read_text().splitlines();hlink=shlex.split(oldlines[-1]);hlink=[v.replace(str(old),str(out)).replace(str(frozen),str(rt)) for v in hlink];hlink[hlink.index('-o')+1]=str(out/'check-parity')
for name,h in oldplan['archive_hashes'].items():
 src=pathlib.Path(name);assert sha(src)==h;shutil.copyfile(src,out/src.name)
env=json.loads((old/'environment.json').read_text());env['LD_LIBRARY_PATH']=f'{rt}:/opt/rocm/lib';env['GGML_CUDA_EAGER_REPLAY']='0'
plan={'scope':'ONEFFN8192/four2048, modescanonical/partitionserial/partitionoverlap; sameworkspace/weights/snapshot; no attention or capture','frozen_runtime_source':str(base),'frozen_source_commit':'bfbfe6421bc57c90a27349ad46dbfbac5ebad7ad','frozen_runtime_hashes':oldplan['runtime_receipt']['files'],'source_sha256':sha(out/'mmb-parity.cu'),'bulk_sha256':sha(out/'mmb-parity-bulk.cuh'),'host_sha256':sha(out/'fixture.cpp'),'compile':cmd,'link':link,'host_compile':hcmd,'host_link':hlink,'cwd':str(build),'environment':env,'link_objects':objects,'archive_hashes':oldplan['archive_hashes'],'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE ONLY',out);raise SystemExit(0)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w') as log:
  for command,limit,cwd in [(cmd,420,out),(link,90,build),(hcmd,420,build),(hlink,90,build)]:subprocess.run(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=limit,check=True,env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL='32',MAX_JOBS='32'))
print('BUILD ONLY complete; inspectresources beforeGPU',out)
