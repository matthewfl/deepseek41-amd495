// Byte-exact actual GGML concat geometry/type checks; no custom device code.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdint>
static void check(ggml_backend_t b,const char*name,ggml_type type,int dim,int64_t d0,int64_t a,int64_t z,bool shifted=false,bool transposed=false){
 auto c=ggml_init({ggml_tensor_overhead()*12+ggml_graph_overhead_custom(16,false),nullptr,true});assert(c);ggml_tensor*x,*base=nullptr,*y;
 if(transposed){base=ggml_new_tensor_2d(c,type,4,3);x=ggml_transpose(c,base);y=ggml_new_tensor_2d(c,type,3,2);}
 else if(dim==0){x=ggml_new_tensor_2d(c,type,a,d0);y=ggml_new_tensor_2d(c,type,z,d0);}
 else {if(shifted){base=ggml_new_tensor_1d(c,type,d0*a+1);x=ggml_view_2d(c,base,d0,a,d0*ggml_type_size(type),ggml_type_size(type));}else x=ggml_new_tensor_2d(c,type,d0,a);y=ggml_new_tensor_2d(c,type,d0,z);}
 auto*out=ggml_concat(c,x,y,dim);ggml_set_output(out);auto*g=ggml_new_graph_custom(c,16,false);ggml_build_forward_expand(g,out);auto buffer=ggml_backend_alloc_ctx_tensors(c,b);assert(buffer);
 if(base){std::vector<unsigned char>raw(ggml_nbytes(base),0x5a);ggml_backend_tensor_set(base,raw.data(),0,raw.size());}
 std::vector<unsigned char>src[2]={std::vector<unsigned char>(ggml_nbytes(x)),std::vector<unsigned char>(ggml_nbytes(y))};for(int j=0;j<2;j++){for(size_t i=0;i<src[j].size();i++)src[j][i]=(i*37+j*71+19)%251;ggml_backend_tensor_set(j?y:(transposed?base:x),src[j].data(),0,src[j].size());}
 assert(ggml_backend_graph_compute(b,g)==GGML_STATUS_SUCCESS);std::vector<unsigned char>actual(ggml_nbytes(out)),expected(actual.size());ggml_backend_tensor_get(out,actual.data(),0,actual.size());const size_t unit=ggml_type_size(type);for(int64_t i1=0;i1<out->ne[1];i1++)for(int64_t i0=0;i0<out->ne[0];i0++){int64_t ix[2]={i0,i1};int which=ix[dim]>=x->ne[dim];if(which)ix[dim]-=x->ne[dim];auto*s=which?y:x;memcpy(expected.data()+i1*out->nb[1]+i0*out->nb[0],src[which].data()+ix[1]*s->nb[1]+ix[0]*s->nb[0],unit);}assert(actual==expected);
 if(shifted){std::vector<unsigned char>guard(unit);ggml_backend_tensor_get(base,guard.data(),0,unit);for(auto v:guard)assert(v==0x5a);}
 uint64_t hash=1469598103934665603ull;for(auto v:actual)hash=(hash^v)*1099511628211ull;printf("PASS %s bytes=%zu hash=%016llx\n",name,actual.size(),(unsigned long long)hash);ggml_backend_buffer_free(buffer);ggml_free(c);
}
int main(){setvbuf(stdout,nullptr,_IONBF,0);auto b=ggml_backend_cuda_init(0);assert(b);ggml_backend_cuda_set_graphs_disabled_override(true);check(b,"F32-eligible-unequal",GGML_TYPE_F32,1,1024,512,1024);check(b,"F16-eligible-unequal",GGML_TYPE_F16,1,1024,512,1024);check(b,"I32-eligible-unequal",GGML_TYPE_I32,1,1024,512,1024);check(b,"BF16-eligible-unequal",GGML_TYPE_BF16,1,1024,512,1024);check(b,"I8-eligible-unequal",GGML_TYPE_I8,1,1024,512,1024);check(b,"F32-unaligned-byte-boundary",GGML_TYPE_F32,1,513,1,2);check(b,"F32-shifted-view-canary",GGML_TYPE_F32,1,512,1,2,true);check(b,"F32-general-dim0",GGML_TYPE_F32,0,3,513,511);check(b,"F32-large-grid-old-path",GGML_TYPE_F32,1,1,40000,30000);check(b,"F32-noncontiguous",GGML_TYPE_F32,1,0,0,0,false,true);ggml_backend_free(b);puts("PASS all typed/fallback cases");}
