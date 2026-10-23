#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
struct Result{std::vector<int32_t> ids;std::vector<float> weights;double us;};
static Result run(ggml_backend_t backend,int q,bool fused,int mode,bool gemm){
 constexpr int n=384,k=6,d=5120;
 auto *ctx=ggml_init({ggml_tensor_overhead()*128+ggml_graph_overhead_custom(128,false),nullptr,true});assert(ctx);
 auto *bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n),*native=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
 auto *mask=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,n);
 auto *raw=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,q);
 auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,q),*gate=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,n);
 auto *inputs=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(inputs);
 std::vector<float> b(n),nb(n),a(n*q),xx(d*q),ww(d*n);std::vector<int32_t> m(n);
 for(int e=0;e<n;++e){b[e]=mode==1?0:0.05f*std::sin(float(e)*1.7f);nb[e]=b[e]+(e==383?20.f:0.f);m[e]=(e==383);}
 for(size_t i=0;i<a.size();++i)a[i]=mode==1?0.f:mode==2?(i%3==0?-100.f:i%3==1?20.f:std::nextafter(20.f,INFINITY)):4.f*std::sin(float(i)*.47f);
 for(size_t i=0;i<xx.size();++i)xx[i]=.1f*std::sin(float(i)*.123f);
 for(size_t i=0;i<ww.size();++i)ww[i]=.05f*std::cos(float(i)*.33f);
 ggml_backend_tensor_set(bias,b.data(),0,b.size()*4);ggml_backend_tensor_set(native,nb.data(),0,nb.size()*4);ggml_backend_tensor_set(mask,m.data(),0,m.size()*4);
 ggml_backend_tensor_set(raw,a.data(),0,a.size()*4);ggml_backend_tensor_set(x,xx.data(),0,xx.size()*4);ggml_backend_tensor_set(gate,ww.data(),0,ww.size()*4);
 auto *logits=gemm?ggml_mul_mat(ctx,gate,x):raw;ggml_tensor *ids,*weights;
 const bool protect=mode==3;
 if(fused){ids=ggml_ds4_router_select(ctx,logits,bias,protect?native:nullptr,protect?mask:nullptr,k);weights=ggml_ds4_router_weights(ctx,logits,ids,6.103515625e-5f,2.5f);}
 else{auto *probs=ggml_sqrt(ctx,ggml_softplus(ctx,logits));ids=ggml_top_k(ctx,ggml_add(ctx,probs,bias),k);
 if(protect){auto *ni=ggml_top_k(ctx,ggml_add(ctx,probs,native),k);ids=ggml_ds4_moe_protected_routes(ctx,ids,ni,mask);}
 weights=ggml_reshape_2d(ctx,ggml_get_rows(ctx,ggml_reshape_3d(ctx,probs,1,n,q),ids),k,q);
 auto *sum=ggml_clamp(ctx,ggml_sum_rows(ctx,weights),6.103515625e-5f,INFINITY);weights=ggml_scale(ctx,ggml_div(ctx,weights,sum),2.5f);}
 auto *graph=ggml_new_graph_custom(ctx,128,false);ggml_build_forward_expand(graph,weights);
 auto alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));assert(ggml_gallocr_alloc_graph(alloc,graph));
 for(int i=0;i<3;++i)assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
 auto start=std::chrono::steady_clock::now();for(int i=0;i<40;++i)assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
 auto end=std::chrono::steady_clock::now();Result r;r.us=std::chrono::duration<double,std::micro>(end-start).count()/40;r.ids.resize(k*q);r.weights.resize(k*q);
 ggml_backend_tensor_get(ids,r.ids.data(),0,r.ids.size()*4);ggml_backend_tensor_get(weights,r.weights.data(),0,r.weights.size()*4);
 ggml_gallocr_free(alloc);ggml_backend_buffer_free(inputs);ggml_free(ctx);return r;
}
int main(){setvbuf(stdout,nullptr,_IOLBF,0);auto *b=ggml_backend_cuda_init(0);assert(b);puts("q,mode,gemm,unfused_us,fused_us,maxabs,ids_exact,weights_exact");
 for(int q=1;q<=5;++q)for(int mode=0;mode<4;++mode)for(bool gemm:{false,true}){auto ref=run(b,q,false,mode,gemm),f=run(b,q,true,mode,gemm);float err=0;for(size_t i=0;i<f.weights.size();++i)err=std::max(err,std::abs(ref.weights[i]-f.weights[i]));bool ids=ref.ids==f.ids;bool exact=std::memcmp(ref.weights.data(),f.weights.data(),f.weights.size()*4)==0;printf("%d,%d,%d,%.3f,%.3f,%.9g,%d,%d\n",q,mode,gemm,ref.us,f.us,err,ids,exact);assert(ids);assert(err<=2e-7f);}
 ggml_backend_free(b);puts("router fusion PASS");}
