#!/usr/bin/env python3
"""Private single PV K64 packet-prefetch control; no backend edits."""
import argparse,pathlib,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
repo=pathlib.Path(__file__).resolve().parents[1]
base=pathlib.Path('/home/llm-server/.cache/ds41-runs/attention-dense-overlap/control.cu').read_text()
h=(repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-two-pass.cuh').read_text();fn=h[h.index('__global__ void pv_tiled'):h.rfind('\n}')]
start=fn.index(' for(int base=0;base<S;base+=64){');end=fn.index('  __syncthreads();',start)
old=fn[start:end]
new=''' PacketSet packets=load_packets(tid,token,dim0,0,p,kv,b,ids,counts,nkv);
 for(int base=0;base<S;base+=64){
  store_packet(weights,values,tid,packets.w0,packets.v0);
  store_packet(weights,values,tid+128,packets.w1,packets.v1);
  store_packet(weights,values,tid+256,packets.w2,packets.v2);
  store_packet(weights,values,tid+384,packets.w3,packets.v3);
'''
fn=fn[:start]+new+fn[end:];needle='  __syncthreads();\n  #pragma unroll\n  for(int kk=0;kk<64;kk+=16)';assert needle in fn
fn=fn.replace(needle,'  __syncthreads();\n  if(base+64<S)packets=load_packets(tid,token,dim0,base+64,p,kv,b,ids,counts,nkv);\n  #pragma unroll\n  for(int kk=0;kk<64;kk+=16)',1)
helper='''
namespace pv_prefetch {
using namespace ds4_prefill_two_pass;
struct PacketSet {uint4 w0,w1,w2,w3,v0,v1,v2,v3;};
__device__ __forceinline__ void load_packet(int packet,int token,int dim0,int base,const half*p,const half*kv,int r,int nkv,uint4 &w,uint4 &v){
 const int row=packet/8,d=(packet%8)*8;
 w=*reinterpret_cast<const uint4*>(p+(size_t(token)*H+row)*S+base+d);
 v=(r>=0&&r<nkv)?*reinterpret_cast<const uint4*>(kv+size_t(r)*D+dim0+d):uint4{};
}
__device__ __forceinline__ PacketSet load_packets(int tid,int token,int dim0,int base,const half*p,const half*kv,const int*b,const int*ids,const int*counts,int nkv){
 PacketSet z;
 int r0=selected_row(token,base+tid/8,b,ids,counts);
 int r1=selected_row(token,base+(tid+128)/8,b,ids,counts);
 int r2=selected_row(token,base+(tid+256)/8,b,ids,counts);
 int r3=selected_row(token,base+(tid+384)/8,b,ids,counts);
 // Resolve ID operands before any payload reads; prevents later ID waits
 // from draining already-issued probability/KV packets. No device opcode.
 asm volatile("" : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3) : : "memory");
 load_packet(tid,token,dim0,base,p,kv,r0,nkv,z.w0,z.v0);
 load_packet(tid+128,token,dim0,base,p,kv,r1,nkv,z.w1,z.v1);
 load_packet(tid+256,token,dim0,base,p,kv,r2,nkv,z.w2,z.v2);
 load_packet(tid+384,token,dim0,base,p,kv,r3,nkv,z.w3,z.v3);
 return z;
}
__device__ __forceinline__ void store_packet(half*weights,half*values,int packet,uint4 w,uint4 v){
 const int row=packet/8,d=(packet%8)*8;
 *reinterpret_cast<uint4*>(weights+row*TILE_LD+d)=w;
 uint16_t *o=reinterpret_cast<uint16_t*>(values)+d*TILE_LD+row;
 o[0*TILE_LD]=v.x&65535;o[1*TILE_LD]=v.x>>16;
 o[2*TILE_LD]=v.y&65535;o[3*TILE_LD]=v.y>>16;
 o[4*TILE_LD]=v.z&65535;o[5*TILE_LD]=v.z>>16;
 o[6*TILE_LD]=v.w&65535;o[7*TILE_LD]=v.w>>16;
}
'''+fn+'\n}\n'
# Insert before hostmain, keep original namespace/functions unchanged.
idx=base.index('int main()');base=base[:idx]+helper+'\n'+base[idx:]
# Main first run remains unchanged canonical baseline; replace old QK comparison/timing.
cut=base.index(' // Compare candidate with preserved baseline');base=base[:cut]+'''
 auto canonical=ar;
 auto run=[&](bool candidate){using namespace ds4_prefill_two_pass;
 pack_q<<<(q.n/2+255)/256,256,0,a>>>(qp.p,q.p,T,coeff.p,true,D,size_t(T)*D);
 qk_tiled<<<dim3(10,T),dim3(32,4),0,a>>>(scores.p,qp.p,kv.p,bounds.p,ids.p,counts.p,T,N,1.f/sqrtf(512.f));
 softmax<<<T*H,256,0,a>>>(prob.p,den.p,scores.p,sink.p);
 if(candidate)pv_prefetch::pv_tiled<<<dim3(8,T),dim3(32,4),0,a>>>(out.p,prob.p,den.p,kv.p,bounds.p,ids.p,counts.p,N,coeff.p,true);
 else pv_tiled<<<dim3(8,T),dim3(32,4),0,a>>>(out.p,prob.p,den.p,kv.p,bounds.p,ids.p,counts.p,N,coeff.p,true);
 OK(hipGetLastError());};
 run(true);OK(hipStreamSynchronize(a));auto candidate=out.get();size_t unequal=0;double maxabs=0,ss=0,rr=0;
 for(size_t i=0;i<canonical.size();++i){double d=double(candidate[i])-canonical[i];unequal+=candidate[i]!=canonical[i];maxabs=fmax(maxabs,fabs(d));ss+=d*d;rr+=double(canonical[i])*canonical[i];}
 printf("PV_FULL_QUALITY elements=%zu unequal=%zu NMSE=%.12g maxabs=%.12g\\n",canonical.size(),unequal,ss/fmax(rr,1e-30),maxabs);assert(unequal==0);
 hipEvent_t begin,end;OK(hipEventCreate(&begin));OK(hipEventCreate(&end));
 for(int arm:{0,1,1,0}){for(int i=0;i<3;++i)run(arm);OK(hipStreamSynchronize(a));OK(hipEventRecord(begin,a));for(int i=0;i<8;++i)run(arm);OK(hipEventRecord(end,a));OK(hipEventSynchronize(end));float ms;OK(hipEventElapsedTime(&ms,begin,end));printf("PIPELINE_ABBA candidate=%d ms=%.9g\\n",arm,ms/8);}
 puts("PASS PV packet-prefetch control");
}
'''
out=a.output/'control.cu';out.write_text(base)
(a.output/'plan.json').write_text(json.dumps({'source':str(out),'source_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'base_binary':'/home/llm-server/.cache/ds41-runs/attention-dense-overlap/control','scope':'PVonly packet K64 prefetch; unchanged QK both arms; resource/ISA gate before GPU'},indent=2)+'\n');print(out)
