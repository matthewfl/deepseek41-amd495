// Standalone exact top512 library support/reject screen. No model weights.
// Physical-map kernel copied from ggml-cuda/fattn.cu (ggml MIT license);
// kept unchanged to compare the complete existing selection/map boundary.
#include "common.cuh"
#include "top-k.cuh"
#include "ggml-backend-impl.h"
#include <rocprim/device/device_segmented_radix_sort.hpp>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>
#define CK(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e));abort();}}while(0)
template<class T,class U>__device__ U ds4_fa_load(const T*p){return U(*p);}
template<class T>__device__ void ds4_fa_visibility_bounds_token(const T*,int*,int,int,int,int);
template <typename Mask, int SORT_WIDTH, bool RATIO4_CAUSAL = false, bool WITH_BOUNDS = false>
__global__ static void ds4_fa_indexed_rows_topk_kernel(
        const Mask    * mask,
        const int32_t * topk,
        int           * selected_rows,
        int           * selected_counts,
        int           * owner_offsets,
        int           * owner_ranks,
        int             n_tokens,
        int             n_kv,
        int             raw_rows,
        int             capacity,
        int             kv_start = 0,
        int             causal_ratio = 4,
        int           * bounds = nullptr) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (t >= n_tokens) return;

    constexpr int N_OWNERS = 256;
    constexpr int INVALID_ROW = 0x7fffffff;
    __shared__ int sorted_rows[SORT_WIDTH];
    __shared__ int owner_counts[N_OWNERS];
    __shared__ int count;

    const int n_comp_rows = n_kv - raw_rows;
    const Mask * token_mask = RATIO4_CAUSAL
        ? nullptr : mask + (size_t) t * n_kv;
    const int32_t * token_topk = topk + (size_t) t * capacity;
    int * token_rows = selected_rows + (size_t) t * capacity;
    int * token_owner_offsets = owner_offsets + (size_t) t * (N_OWNERS + 1);
    int * token_owner_ranks = owner_ranks + (size_t) t * capacity;

    int row = INVALID_ROW;
    if (tid < capacity) {
        const int comp = token_topk[tid];
        const int physical = raw_rows + comp;
        bool visible = comp >= 0 && comp < n_comp_rows;
        if constexpr (RATIO4_CAUSAL) {
            visible = visible && comp < (kv_start + t + 1) / causal_ratio;
        } else {
            visible = visible &&
                ds4_fa_load<Mask, Mask>(token_mask + physical) > -1.0e20f;
        }
        if (visible) {
            row = physical;
        }
    }
    sorted_rows[tid] = row;
    if (tid < N_OWNERS) owner_counts[tid] = 0;
    __syncthreads();

    // An ascending input (identity row lists) is its own sorted order:
    // skipping the network leaves the same array.
    const bool already_sorted =
        __syncthreads_and(tid == 0 || sorted_rows[tid - 1] <= sorted_rows[tid]) != 0;
    if (!already_sorted) {
        for (int width = 2; width <= SORT_WIDTH; width <<= 1) {
            for (int stride = width >> 1; stride > 0; stride >>= 1) {
                const int peer = tid ^ stride;
                if (peer > tid) {
                    const int lhs = sorted_rows[tid];
                    const int rhs = sorted_rows[peer];
                    const bool ascending = (tid & width) == 0;
                    if ((lhs > rhs) == ascending) {
                        sorted_rows[tid] = rhs;
                        sorted_rows[peer] = lhs;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Valid rows sort first (INVALID_ROW is the maximum), so the count of
    // valid entries is the prefix length.
    const int valid_total = __syncthreads_count(row != INVALID_ROW);
    if (tid == 0) {
        count = valid_total;
        selected_counts[t] = valid_total;
    }
    __syncthreads();

    if (tid < count) {
        token_rows[tid] = sorted_rows[tid];
        atomicAdd(owner_counts + (sorted_rows[tid] & (N_OWNERS - 1)), 1);
    }
    __syncthreads();

    if (tid == 0) {
        int prefix = 0;
        for (int owner = 0; owner < N_OWNERS; ++owner) {
            token_owner_offsets[owner] = prefix;
            prefix += owner_counts[owner];
        }
        token_owner_offsets[N_OWNERS] = prefix;
    }
    __syncthreads();

    if (tid < N_OWNERS) {
        int write = token_owner_offsets[tid];
        for (int rank = 0; rank < count; ++rank) {
            if ((sorted_rows[rank] & (N_OWNERS - 1)) == tid) {
                token_owner_ranks[write++] = rank;
            }
        }
    }

    if constexpr (WITH_BOUNDS) {
        if (tid < warpSize) {
            ds4_fa_visibility_bounds_token<Mask>(mask, bounds, t, n_kv, raw_rows, tid);
        }
    }
}

static __global__ void pack_keys(const float *scores,uint32_t *keys,int *ids,unsigned *offsets,int n,int q){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<=q)offsets[i]=i*n;
 if(i<n*q){uint32_t bits=__float_as_uint(scores[i]);uint32_t ordered=(bits&0x80000000u)?~bits:bits^0x80000000u;keys[i]=ordered?ordered:1;ids[i]=i%n;}
}
static __global__ void extract_ids(const int*sorted,int*out,int n,int q){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<512*q)out[i]=sorted[(i/512)*n+i%512];}
static hipStream_t stream;
struct Maps {
 int *rows,*counts,*offsets,*ranks;int q;
 explicit Maps(int count):q(count){CK(hipMalloc(&rows,q*512*4));CK(hipMalloc(&counts,q*4));CK(hipMalloc(&offsets,q*257*4));CK(hipMalloc(&ranks,q*512*4));}
 void run(const int *ids,int n){ds4_fa_indexed_rows_topk_kernel<half,512,true,false><<<q,512,0,stream>>>(nullptr,ids,rows,counts,offsets,ranks,q,n+128,128,512,n*4-8,4);CK(hipGetLastError());}
 void compare(Maps &other){
  std::vector<int>a(q),b(q);CK(hipMemcpy(a.data(),counts,q*4,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),other.counts,q*4,hipMemcpyDeviceToHost));if(a!=b){for(int t=0;t<q;++t)fprintf(stderr,"map count t%d baseline%d candidate%d\n",t,a[t],b[t]);abort();}
  std::vector<int>x(q*512),y(x.size()),u(q*257),v(u.size());
  for(auto pair:{std::pair<int*,int*>{rows,other.rows},{ranks,other.ranks}}){CK(hipMemcpy(x.data(),pair.first,x.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(y.data(),pair.second,y.size()*4,hipMemcpyDeviceToHost));for(int t=0;t<q;++t)assert(!memcmp(x.data()+t*512,y.data()+t*512,a[t]*4));}
  CK(hipMemcpy(u.data(),offsets,u.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(v.data(),other.offsets,v.size()*4,hipMemcpyDeviceToHost));assert(u==v);
 }
 ~Maps(){for(void*p:{(void*)rows,(void*)counts,(void*)offsets,(void*)ranks})CK(hipFree(p));}
};
int main(){
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);auto backend=ggml_backend_cuda_init(0);assert(backend);auto *native=static_cast<ggml_backend_cuda_context*>(backend->context);stream=native->stream();
 puts("cols,q,pattern,temp_bytes,total_candidate_bytes,baseline_full_ms,library_full_ms,exact_ids_and_maps");
 for(int n:{32768,65536})for(int q:{1,2,3,4,5}){
  auto c=ggml_init({1u<<20,nullptr,true});auto source=ggml_new_tensor_2d(c,GGML_TYPE_F32,n,q);auto top=ggml_top_k(c,source,512);auto buffer=ggml_backend_alloc_ctx_tensors(c,backend);assert(buffer);
  const auto *scores=static_cast<const float*>(source->data);auto *baseline_ids=static_cast<int*>(top->data);
  uint32_t *ki,*ko;int *vi,*vo,*selected;unsigned *offsets;CK(hipMalloc(&ki,size_t(n)*q*4));CK(hipMalloc(&ko,size_t(n)*q*4));CK(hipMalloc(&vi,size_t(n)*q*4));CK(hipMalloc(&vo,size_t(n)*q*4));CK(hipMalloc(&selected,q*512*4));CK(hipMalloc(&offsets,(q+1)*4));
  size_t bytes=0;CK(rocprim::segmented_radix_sort_pairs_desc(nullptr,bytes,ki,ko,vi,vo,n*q,q,offsets,offsets+1,0,32,stream));
  const size_t total=bytes+size_t(n)*q*16+q*512*4+(q+1)*4;
  if(total>16u<<20){printf("REJECT n%d q%d scratch%zu over16MiB\n",n,q,total);abort();}
  void *scratch;CK(hipMalloc(&scratch,bytes));Maps bm(q),cm(q);
  auto baseline=[&](){ggml_cuda_op_top_k(*native,top);bm.run(baseline_ids,n);};
  auto candidate=[&](){pack_keys<<<(n*q+255)/256,256,0,stream>>>(scores,ki,vi,offsets,n,q);CK(hipGetLastError());CK(rocprim::segmented_radix_sort_pairs_desc(scratch,bytes,ki,ko,vi,vo,n*q,q,offsets,offsets+1,0,32,stream));extract_ids<<<(q*512+255)/256,256,0,stream>>>(vo,selected,n,q);CK(hipGetLastError());cm.run(selected,n);};
  for(int pattern=0;pattern<3;++pattern){
   std::mt19937 rng(495+q);std::vector<float>x(size_t(n)*q);for(size_t i=0;i<x.size();++i)x[i]=pattern==1?float(int(i%17)-8):float(int(rng()%200001)-100000)*.00001f;
   if(pattern==2){const uint32_t bits[]={0x7f800000,0xff800000,0x00000000,0x80000000,0x7fc00000,0xffc00000,0xffffffff,0xfffffffe};for(int t=0;t<q;++t)for(int i=0;i<8;++i)memcpy(&x[size_t(t)*n+i],bits+i,4);}
   ggml_backend_tensor_set(source,x.data(),0,x.size()*4);baseline();candidate();CK(hipDeviceSynchronize());
   std::vector<int>b(q*512),a(b.size());CK(hipMemcpy(b.data(),baseline_ids,b.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(a.data(),selected,a.size()*4,hipMemcpyDeviceToHost));assert(a==b);bm.compare(cm);
   // Independent CPU radix-key oracle: exact float bits (including signedzero
   // and NaNs), stable ascending original ID for every equal encoded key.
   for(int t=0;t<q;++t){std::vector<int>gold(n);std::iota(gold.begin(),gold.end(),0);auto key=[&](int i){uint32_t z;memcpy(&z,&x[size_t(t)*n+i],4);z=(z&0x80000000u)?~z:z^0x80000000u;return z?z:1;};std::stable_sort(gold.begin(),gold.end(),[&](int i,int j){return key(i)>key(j);});assert(!memcmp(gold.data(),a.data()+t*512,512*4));}
   hipEvent_t start,stop;CK(hipEventCreate(&start));CK(hipEventCreate(&stop));std::vector<float>time[2];
   for(int trial=0;trial<5;++trial)for(int order=0;order<2;++order){int mode=(trial+order)%2;CK(hipEventRecord(start,stream));for(int repeat=0;repeat<10;++repeat){if(mode)candidate();else baseline();}CK(hipEventRecord(stop,stream));CK(hipEventSynchronize(stop));float ms;CK(hipEventElapsedTime(&ms,start,stop));time[mode].push_back(ms/10);}
   for(auto &v:time)std::sort(v.begin(),v.end());printf("%d,%d,%d,%zu,%zu,%.9f,%.9f,1\n",n,q,pattern,bytes,total,time[0][2],time[1][2]);fflush(stdout);CK(hipEventDestroy(start));CK(hipEventDestroy(stop));
  }
  for(void*p:{(void*)ki,(void*)ko,(void*)vi,(void*)vo,(void*)selected,(void*)offsets,scratch})CK(hipFree(p));ggml_backend_buffer_free(buffer);ggml_free(c);
 }
 ggml_backend_free(backend);
}
