// Actual GGML copy-path discriminator; no model or custom device kernel.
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
#define H(x) assert((x)==hipSuccess)
int main(int argc,char**argv){assert(argc==2);bool mapped=!strcmp(argv[1],"mapped");setvbuf(stdout,nullptr,_IONBF,0);
using namespace luce::common;auto pool=PinnedOwnerPool::create(8<<20);auto bank=MandatoryWorkspaceBank::create_pinned(pool,size_t(3)<<30);auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,1<<20,pool);auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);if(!mapped)assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
auto c=ggml_init({ggml_tensor_overhead()*48+ggml_graph_overhead_custom(64,false),nullptr,true});assert(c);ggml_tensor*x[4],*n[4],*cat[3];auto*w=ggml_new_tensor_1d(c,GGML_TYPE_F32,5120);auto*g=ggml_new_graph_custom(c,64,false);for(int i=0;i<4;i++){x[i]=ggml_new_tensor_2d(c,GGML_TYPE_F32,5120,2048);n[i]=ggml_mul(c,ggml_rms_norm(c,x[i],1e-6f),w);ggml_set_output(n[i]);}auto*y=n[0];for(int i=1;i<4;i++)y=cat[i-1]=ggml_concat(c,y,n[i],1);ggml_set_output(y);ggml_build_forward_expand(g,y);
MandatoryWorkspaceBank::Ticket ticket;if(mapped){size_t f,t;H(hipMemGetInfo(&f,&t));assert(ggml_backend_cuda_set_host_spill(0,f+(size_t(512)<<20),size_t(2)<<30));ticket=bank->try_acquire(size_t(1)<<30,MandatoryWorkspaceBank::Domain::Foreground);assert(ticket);}
auto b=ggml_backend_alloc_ctx_tensors(c,backend);assert(b);if(mapped){ticket.mark_materialized();assert(ggml_backend_cuda_host_spill_bytes(0));ggml_backend_cuda_set_host_spill(0,0,0);}
auto receipt=[&](const char*name,ggml_tensor*t){hipPointerAttribute_t a{};H(hipPointerGetAttributes(&a,t->data));printf("OWNER %s ptr=%p bytes=%zu type=%d host=%p device=%p managed=%d\n",name,t->data,ggml_nbytes(t),int(a.type),a.hostPointer,a.devicePointer,a.isManaged);};for(int i=0;i<4;i++){receipt("input",x[i]);receipt("normalized",n[i]);}for(auto*t:cat)receipt("concat",t);
std::vector<float> in(5120*2048),weight(5120,1),ref(in.size()),out(in.size()*4);ggml_backend_tensor_set(w,weight.data(),0,weight.size()*4);for(int m=0;m<4;m++){for(size_t j=0;j<in.size();j++)in[j]=float(int((j*17+m*31)%257)-128)*.003f;ggml_backend_tensor_set(x[m],in.data(),0,in.size()*4);}assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
roctxRangePushA(mapped?"concat.mapped":"concat.native");auto t0=std::chrono::steady_clock::now();assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);auto t1=std::chrono::steady_clock::now();roctxRangePop();printf("TARGET wall_ms=%.9g expected_D2D_bytes=41943040,41943040,83886080,41943040,125829120,41943040\n",std::chrono::duration<double,std::milli>(t1-t0).count());ggml_backend_tensor_get(y,out.data(),0,out.size()*4);for(int m=0;m<4;m++){ggml_backend_tensor_get(n[m],ref.data(),0,ref.size()*4);assert(!memcmp(ref.data(),out.data()+m*ref.size(),ref.size()*4));}puts("PASS full concat output bitwise against four normalized outputs");ggml_backend_buffer_free(b);if(mapped){assert(!ggml_backend_cuda_host_spill_bytes(0));bank->retire_after_physical_free(std::move(ticket),false);}ggml_free(c);if(!mapped)assert(ggml_backend_cuda_set_workspace_provider(backend,{}));ggml_backend_free(backend);provider.reset();assert(!bank->snapshot().physical);puts("PASS physical refund");}
