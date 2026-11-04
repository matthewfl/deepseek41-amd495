// Model-free exact scheduling screen: compile with the actual scorer TU.
#include "ggml-cuda/ds4-indexer.cu"
#include "ggml-backend-impl.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <cstring>
#define HC(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e)); return 2;} }while(0)
int main(){
 auto backend=ggml_backend_cuda_init(0); if(!backend)return 2;
 auto &cuda_ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);
 const char *context_env=std::getenv("DS41_INDEXER_SCREEN_CONTEXT");
 const int context=context_env?std::atoi(context_env):65536;
 if(context!=65536&&context!=131072){fprintf(stderr,"screen context must be 65536 or 131072\n");return 2;}
 for(int ratio: {1,2,4}) for(int nt: {1,2,3,4,5}) for(int tail: {0,7}) {
 const int page=128/ratio, visible=context/ratio-tail, n=(visible+255)/256*256, phys=(n+page-1)/page*page, heads=32;
 std::vector<half> keys((size_t)phys*128); std::vector<float> q((size_t)nt*heads*128),w(nt*heads),mask((size_t)n*nt,-1e30f),a(n*nt),b(n*nt); std::vector<int> map(n);
 for(size_t i=0;i<keys.size();i++) keys[i]=__float2half(float(int((i*17+11)%101)-50)/64);
 for(size_t i=0;i<q.size();i++)q[i]=float(int((i*13+7)%79)-39)/64;
 for(size_t i=0;i<w.size();i++)w[i]=float(int(i%11)-5)/16;
 for(int i=0;i<n;i++)map[i]= i<visible ? ((phys/page-1-i/page)*page+i%page):0;
 for(int t=0;t<nt;t++)for(int i=0;i<visible;i++)mask[t*n+i]=0;
 // Poison future columns in the final visible physical page. Independent
 // WMMA columns must prevent these NaNs from affecting visible scores.
 if(visible%page)for(int i=map[visible-1]+1;i<(map[visible-1]/page+1)*page;i++)for(int d=0;d<128;d++)keys[(size_t)i*128+d]=__float2half(NAN);
 half *dk; float *dq,*dw,*dm,*da,*db; int* di;
 HC(hipMalloc(&dk,keys.size()*2)); HC(hipMalloc(&dq,q.size()*4)); HC(hipMalloc(&dw,w.size()*4));HC(hipMalloc(&dm,mask.size()*4));HC(hipMalloc(&da,a.size()*4));HC(hipMalloc(&db,b.size()*4));HC(hipMalloc(&di,n*4));
 HC(hipMemcpy(dk,keys.data(),keys.size()*2,hipMemcpyHostToDevice));HC(hipMemcpy(dq,q.data(),q.size()*4,hipMemcpyHostToDevice));HC(hipMemcpy(dw,w.data(),w.size()*4,hipMemcpyHostToDevice));HC(hipMemcpy(dm,mask.data(),mask.size()*4,hipMemcpyHostToDevice));HC(hipMemcpy(di,map.data(),n*4,hipMemcpyHostToDevice));
 auto run=[&](bool direct){dim3 grid((n+127)/128,nt); if(direct)ds4_indexer_score_decode_wmma_kernel<false,true><<<grid,256>>>(db,dq,dw,dk,dm,n,context-1,heads,ratio,di,phys);else ds4_indexer_score_decode_wmma_kernel<false,false><<<grid,256>>>(da,dq,dw,dk,dm,n,context-1,heads,ratio,di,phys);};
 run(false);run(true); HC(hipDeviceSynchronize()); HC(hipMemcpy(a.data(),da,a.size()*4,hipMemcpyDeviceToHost));HC(hipMemcpy(b.data(),db,b.size()*4,hipMemcpyDeviceToHost));
 if(memcmp(a.data(),b.data(),a.size()*4)){fprintf(stderr,"MISMATCH ratio%d q%d tail%d\n",ratio,nt,tail);return 1;}
 for(float v:b)if(!std::isfinite(v)){fprintf(stderr,"nonfinite\n");return 1;}
 std::vector<int> ia(n),ib(n);std::iota(ia.begin(),ia.end(),0);ib=ia;
 for(int t=0;t<nt;t++){auto order=[&](const auto&v){return[&v,t,n](int i,int j){return v[t*n+i]!=v[t*n+j]?v[t*n+i]>v[t*n+j]:i<j;};};std::partial_sort(ia.begin(),ia.begin()+512,ia.end(),order(a));std::partial_sort(ib.begin(),ib.begin()+512,ib.end(),order(b));if(!std::equal(ia.begin(),ia.begin()+512,ib.begin()))return 1;}
 // Exercise actual host dispatch, including generic arbitrary-map fallback.
 ggml_init_params ip{1024*1024,nullptr,true}; auto ctx=ggml_init(ip);
 auto tq=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,heads,nt);tq->data=dq;
 auto tw=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,heads,nt);tw->data=dw;
 auto tk=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,128,phys);tk->data=dk;
 auto tm=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,nt);tm->data=dm;
 auto ti=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,n);ti->data=di;
 auto out=ggml_ds4_indexer_score_tokenwise_mapped(ctx,tq,tw,tk,ti,tm,context-1,ratio);out->data=db;
 int policy=page;memcpy((char*)out->op_params+3*sizeof(int),&policy,sizeof(policy));
 auto count=ggml_backend_cuda_get_indexer_direct_paged_launch_count();
 ggml_cuda_op_ds4_indexer_score(cuda_ctx,out);HC(hipDeviceSynchronize());
 if(ggml_backend_cuda_get_indexer_direct_paged_launch_count()!=count+1)return 1;
 HC(hipMemcpy(b.data(),db,b.size()*4,hipMemcpyDeviceToHost));if(memcmp(a.data(),b.data(),a.size()*4))return 1;
 policy=0;memcpy((char*)out->op_params+3*sizeof(int),&policy,sizeof(policy));
 // Arbitrary row order must stay on the generic implementation.
 std::reverse(map.begin(),map.begin()+visible);HC(hipMemcpy(di,map.data(),n*4,hipMemcpyHostToDevice));run(false);
 ggml_cuda_op_ds4_indexer_score(cuda_ctx,out);HC(hipDeviceSynchronize());
 if(ggml_backend_cuda_get_indexer_direct_paged_launch_count()!=count+1)return 1;
 HC(hipMemcpy(a.data(),da,a.size()*4,hipMemcpyDeviceToHost));HC(hipMemcpy(b.data(),db,b.size()*4,hipMemcpyDeviceToHost));if(memcmp(a.data(),b.data(),a.size()*4))return 1;
 std::reverse(map.begin(),map.begin()+visible);HC(hipMemcpy(di,map.data(),n*4,hipMemcpyHostToDevice));ggml_free(ctx);
 double ms[2];for(int k=0;k<2;k++){hipEvent_t s,e;hipEventCreate(&s);hipEventCreate(&e);for(int i=0;i<3;i++)run(k);hipEventRecord(s);for(int i=0;i<20;i++)run(k);hipEventRecord(e);hipEventSynchronize(e);float elapsed;hipEventElapsedTime(&elapsed,s,e);ms[k]=elapsed/20;hipEventDestroy(s);hipEventDestroy(e);}
 printf("context=%d ratio=%d q=%d tail=%d staged_ms=%.4f direct_ms=%.4f speedup=%.3f bitexact=1 top512=1 finite=1\n",context,ratio,nt,tail,ms[0],ms[1],ms[0]/ms[1]);fflush(stdout);
 hipFree(dk);hipFree(dq);hipFree(dw);hipFree(dm);hipFree(da);hipFree(db);hipFree(di);
 }return 0;}
