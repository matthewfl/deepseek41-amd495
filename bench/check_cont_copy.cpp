// Independent byte-copy gate; actual GGML CONT, no model or new math.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <hip/hip_runtime.h>
#include <roctracer/roctx.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdlib>
#define H(x) assert((x)==hipSuccess)
using namespace luce::common;
static void check(ggml_backend_t backend,const std::shared_ptr<MandatoryWorkspaceBank>&bank,bool mapped,const char*name,ggml_type type,size_t bytes,int layout=0,bool convert=false,bool timed=false){
 const size_t unit=ggml_type_size(type);assert(bytes%unit==0);auto c=ggml_init({ggml_tensor_overhead()*12+ggml_graph_overhead_custom(16,false),nullptr,true});assert(c);ggml_tensor*src,*base=nullptr;
 if(layout==1){base=ggml_new_tensor_1d(c,type,bytes/unit+1);src=ggml_view_1d(c,base,bytes/unit,unit);}else if(layout==2){base=ggml_new_tensor_2d(c,type,4096,257);src=ggml_transpose(c,base);bytes=ggml_nbytes(src);}else src=ggml_new_tensor_1d(c,type,bytes/unit);
 auto*dst=convert?ggml_cast(c,src,GGML_TYPE_BF16):layout==3?ggml_cpy(c,src,src):ggml_cont(c,src);ggml_set_output(dst);auto*g=ggml_new_graph_custom(c,16,false);ggml_build_forward_expand(g,dst);
 MandatoryWorkspaceBank::Ticket ticket;if(mapped){size_t f,t;H(hipMemGetInfo(&f,&t));size_t bound=bytes+ggml_nbytes(dst)+(1<<20);assert(ggml_backend_cuda_set_host_spill(0,f+(size_t(512)<<20),bound));ticket=bank->try_acquire(bound,MandatoryWorkspaceBank::Domain::Foreground);assert(ticket);}auto buffer=ggml_backend_alloc_ctx_tensors(c,backend);assert(buffer);if(mapped){assert(ggml_backend_cuda_host_spill_bytes(0));ticket.mark_materialized();ggml_backend_cuda_set_host_spill(0,0,0);}for(auto*t:{src,dst}){hipPointerAttribute_t a{};H(hipPointerGetAttributes(&a,t->data));printf("OWNER %s ptr=%p bytes=%zu type=%d host=%p device=%p buft=%s\n",name,t->data,ggml_nbytes(t),int(a.type),a.hostPointer,a.devicePointer,ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)));}
 std::vector<unsigned char>input(bytes),actual(ggml_nbytes(dst)),expected(actual.size());for(size_t i=0;i<bytes;i++)input[i]=(i*19+71)%251;if(convert){assert(type==GGML_TYPE_F32);for(size_t i=0;i<bytes/4;i++){float f=float(int(i%257)-128)/32;memcpy(input.data()+i*4,&f,4);ggml_bf16_t b=ggml_fp32_to_bf16(f);memcpy(expected.data()+i*2,&b,2);}}
 else if(layout==2){for(int64_t j=0;j<src->ne[1];j++)for(int64_t i=0;i<src->ne[0];i++)memcpy(expected.data()+j*dst->nb[1]+i*dst->nb[0],input.data()+j*src->nb[1]+i*src->nb[0],unit);}else expected=input;
 if(layout==1){std::vector<unsigned char>all(bytes+unit,0x5a);memcpy(all.data()+unit,input.data(),bytes);ggml_backend_tensor_set(base,all.data(),0,all.size());}else ggml_backend_tensor_set(layout==2?base:src,input.data(),0,bytes);
 for(int i=0;i<3;i++)assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
 if(timed){int repeats=getenv("DS41_CPY_TRACE_ONLY")?1:3;for(int window=0;window<3;window++){roctxRangePushA(mapped?"copy.mapped.big":"copy.native.big");auto t0=std::chrono::steady_clock::now();for(int repeat=0;repeat<repeats;repeat++)assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);auto t1=std::chrono::steady_clock::now();roctxRangePop();printf("COPY_TIME window=%d repeats=%d bytes=%zu wall_ms=%.12g\n",window,repeats,bytes,std::chrono::duration<double,std::milli>(t1-t0).count()/repeats);}}
 ggml_backend_tensor_get(dst,actual.data(),0,actual.size());assert(actual==expected);std::vector<unsigned char>after(bytes);ggml_backend_tensor_get(layout==2?base:src,after.data(),0,bytes);assert(after==input);
 if(layout==1){std::vector<unsigned char>guard(unit);ggml_backend_tensor_get(base,guard.data(),0,unit);for(auto v:guard)assert(v==0x5a);}
 if(timed&&getenv("DS41_CPY_CAPTURE")){auto stream=(hipStream_t)ggml_backend_cuda_get_stream(backend);hipGraph_t graph;hipGraphExec_t exec;H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));assert(ggml_backend_graph_compute_async(backend,g)==GGML_STATUS_SUCCESS);H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));for(int r=0;r<3;r++){H(hipGraphLaunch(exec,stream));H(hipStreamSynchronize(stream));ggml_backend_tensor_get(dst,actual.data(),0,actual.size());assert(actual==expected);}H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));puts("PASS capture three exact replays");}
 printf("PASS %s bytes=%zu mapped=%d full_byte_oracle=1 source_immutable=1\n",name,bytes,mapped);ggml_backend_buffer_free(buffer);if(mapped){assert(!ggml_backend_cuda_host_spill_bytes(0));bank->retire_after_physical_free(std::move(ticket),false);}ggml_free(c);
}
int main(int argc,char**argv){assert(argc==2);setvbuf(stdout,nullptr,_IONBF,0);bool mapped=!strcmp(argv[1],"mapped");auto pool=PinnedOwnerPool::create(8<<20);auto bank=MandatoryWorkspaceBank::create_pinned(pool,size_t(3)<<30);auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,1<<20,pool);auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);if(!mapped)assert(ggml_backend_cuda_set_workspace_provider(backend,provider));for(auto t:{GGML_TYPE_F32,GGML_TYPE_F16,GGML_TYPE_BF16,GGML_TYPE_I32,GGML_TYPE_I8})check(backend,bank,mapped,ggml_type_name(t),t,4<<20);check(backend,bank,mapped,"below_floor",GGML_TYPE_F32,4096);check(backend,bank,mapped,"unaligned_size",GGML_TYPE_F32,(1<<20)+4);check(backend,bank,mapped,"shifted_view_canary",GGML_TYPE_F32,4<<20,1);check(backend,bank,mapped,"noncontiguous",GGML_TYPE_F32,4<<20,2);check(backend,bank,mapped,"same_address",GGML_TYPE_F32,4<<20,3);check(backend,bank,mapped,"conversion_F32_BF16",GGML_TYPE_F32,4<<20,0,true);check(backend,bank,mapped,"score_shape_CONT",GGML_TYPE_F32,size_t(512)<<20,0,false,true);if(!mapped)assert(ggml_backend_cuda_set_workspace_provider(backend,{}));ggml_backend_free(backend);provider->context_destroyed();provider.reset();assert(!bank->snapshot().used);puts("PASS all copies/fallbacks and complete physical refund");}
