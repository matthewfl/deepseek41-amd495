// Main target head only. Approximate shortlist is NOT a logit distribution.
#include "ds41-vocab.cuh"
#if defined(GGML_USE_HIP)
namespace {
static __device__ float bf16_value(uint16_t x) { return __uint_as_float(unsigned(x) << 16); }
static __global__ void pack_binary(const uint16_t * w, unsigned * packed, int vocab) {
    int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float sums[256];
    float sum = 0;
    for (int i = lane; i < 5120; i += 256) sum += fabsf(bf16_value(w[size_t(row)*5120+i]));
    sums[lane] = sum; __syncthreads();
    for (int d=128; d; d/=2) { if(lane<d) sums[lane]+=sums[lane+d]; __syncthreads(); }
    if(lane==0) reinterpret_cast<float *>(packed+size_t(vocab)*160)[row] = sums[0]/5120.f;
    for(int j=lane; j<160; j+=256) {
        unsigned word=0;
        for(int k=0;k<32;k++) word |= unsigned(bf16_value(w[size_t(row)*5120+j*32+k])>=0) << k;
        packed[size_t(row)*160+j] = word;
    }
}
static __global__ void quant_query(const float* q,unsigned* packed,float* scale) {
 __shared__ float maxima[256];int tid=threadIdx.x;float m=0;
 for(int i=tid;i<5120;i+=256)m=fmaxf(m,fabsf(q[i]));maxima[tid]=m;__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]=fmaxf(maxima[tid],maxima[tid+d]);__syncthreads();}
 float s=maxima[0]>0?maxima[0]/127.f:1.f;if(tid==0)*scale=s;
 int total=0;
 for(int word=tid;word<1280;word+=256){int group=word%160,j=word/160;unsigned v=0;
  for(int b=0;b<4;b++){int a=__float2int_rn(q[group*32+j+8*b]/s);a=max(-127,min(127,a));total+=a;v|=(unsigned(a)&255)<<(b*8);}
  packed[word]=v;
 }
 maxima[tid]=float(total);__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]+=maxima[tid+d];__syncthreads();}
 if(tid==0)scale[1]=maxima[0];
}
template<int WARPS,int ROWS> static __global__ void scan_dot(const unsigned* w,const float* scales,
 const unsigned* q,const float* qs,float* out, int vocab) {
 int lane=threadIdx.x%32;int first=(blockIdx.x*WARPS+threadIdx.x/32)*ROWS;
 int sums[ROWS]={0};
 #pragma unroll
 for(int j=0;j<5;j++) {
  int col=j*32+lane;
  #pragma unroll
  for(int r=0;r<ROWS;r++) {int row=first+r;if(row<vocab){unsigned v=w[row*160+col];int acc=sums[r];
   #pragma unroll
   for(int k=0;k<8;k++) {
    unsigned a=(v>>k)&0x01010101u;
    acc=__builtin_amdgcn_sudot4(false,a,true,q[k*160+col],acc,false);
   }
   sums[r]=acc;
  }}
 }
 #pragma unroll
 for(int r=0;r<ROWS;r++){int a=sums[r];for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);if(lane==0&&first+r<vocab)out[first+r]=(float(a)*2.f-qs[1])*scales[first+r]*(*qs);}
}
template<int Q,int WARPS,int ROWS> static __global__ void scan_batch(const unsigned* w,const float* scales,
 const unsigned* q,const float* qs,float* out, int vocab) {
 int lane=threadIdx.x%32;int first=(blockIdx.x*WARPS+threadIdx.x/32)*ROWS;
 int sums[Q][ROWS]={0};
 #pragma unroll
 for(int j=0;j<5;j++) {
  int col=j*32+lane;
  #pragma unroll
  for(int r=0;r<ROWS;r++) {int row=first+r;if(row<vocab){unsigned v=w[row*160+col];for(int z=0;z<Q;++z){int acc=sums[z][r];
   #pragma unroll
   for(int k=0;k<8;k++) {
    unsigned a=(v>>k)&0x01010101u;
    acc=__builtin_amdgcn_sudot4(false,a,true,q[z*1280+k*160+col],acc,false);
   }
   sums[z][r]=acc;}
  }}
 }
 #pragma unroll
 for(int z=0;z<Q;++z) for(int r=0;r<ROWS;r++){int a=sums[z][r];for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);if(lane==0&&first+r<vocab)out[z*vocab+first+r]=(float(a)*2.f-qs[z*2+1])*scales[first+r]*qs[z*2];}
}

static __global__ void add_vocab_bias(float * scores, const float * bias, const int * ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) scores[i] += bias[ids ? ids[i] : i];
}
__device__ unsigned ordered(float x) {unsigned u=__float_as_uint(x);return (u>>31)?~u:(u^0x80000000u);}
static __global__ void init(unsigned* s,unsigned* h,int k) {int t=threadIdx.x;h[t]=0;if(t==0){s[0]=0;s[1]=k;s[2]=s[3]=0;}}
static __global__ void histogram(const float* x,unsigned* s,unsigned* h,int n,int shift) {
 __shared__ unsigned local[256];int t=threadIdx.x;local[t]=0;__syncthreads();
 unsigned mask=shift==24?0:0xffffffffu<<(shift+8);
 for(int i=blockIdx.x*blockDim.x+t;i<n;i+=gridDim.x*blockDim.x){unsigned key=ordered(x[i]);if((key&mask)==s[0])atomicAdd(local+((key>>shift)&255),1);}
 __syncthreads();if(local[t])atomicAdd(h+t,local[t]);
}
static __global__ void threshold(unsigned* s,unsigned* h,int shift) {
 if(threadIdx.x==0){unsigned rank=s[1];for(int b=255;b>=0;b--){if(rank<=h[b]){s[0]|=unsigned(b)<<shift;s[1]=rank;break;}rank-=h[b];}}
 __syncthreads();h[threadIdx.x]=0;
}
static __global__ void compact(const float* x,int* ids,unsigned* s,int n,int k) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;unsigned key=ordered(x[i]);
 if(key>s[0]){unsigned at=atomicAdd(s+2,1);ids[at]=i;}
 else if(key==s[0]){unsigned at=atomicAdd(s+3,1);if(at<s[1])ids[k-s[1]+at]=i;}
}

static __global__ void rerank(const uint16_t * w, const float * q, const int * ids, float * scores, int count) {
    int lane=threadIdx.x%32, row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=count)return;
    int id=ids[row]; float a=0;
    for(int j=lane;j<5120;j+=32) a=fmaf(bf16_value(w[size_t(id)*5120+j]),q[j],a);
    for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);
    if(lane==0)scores[row]=a;
}
static __global__ void best_id(const float * scores,const int * ids,int k,int * out) {
    __shared__ float val[256]; __shared__ int ix[256];
    int t=threadIdx.x; float best=-INFINITY; int id=INT_MAX;
    for(int j=t;j<k;j+=256) if(scores[j]>best || (scores[j]==best && ids[j]<id)) {best=scores[j];id=ids[j];}
    val[t]=best;ix[t]=id;__syncthreads();
    for(int d=128;d;d/=2){if(t<d&&(val[t+d]>val[t]||(val[t+d]==val[t]&&ix[t+d]<ix[t]))){val[t]=val[t+d];ix[t]=ix[t+d];}__syncthreads();}
    if(t==0)*out=ix[0];
}
} // namespace
#endif
void ggml_cuda_op_ds41_vocab_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    pack_binary<<<dst->src[0]->ne[1],256,0,ctx.stream()>>>(
        static_cast<const uint16_t *>(dst->src[0]->data), static_cast<unsigned *>(dst->data), int(dst->src[0]->ne[1]));
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_ABORT("binary vocabulary packing requires HIP");
#endif
}
void ggml_cuda_op_ds41_vocab_top1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int vocab=int(dst->src[0]->ne[1]), lanes=int(dst->src[2]->ne[1]);
    const int k=ggml_get_op_params_i32(dst,0);
    auto * out=static_cast<int *>(dst->data);
    auto * query_words=reinterpret_cast<unsigned *>(out+lanes);
    const bool batched=lanes==2 || lanes==3;
    const int scan_lanes=batched?lanes:1;
    auto * qs=reinterpret_cast<float *>(query_words+scan_lanes*1280);
    auto * scores=qs+scan_lanes*2;
    auto * ids=reinterpret_cast<int *>(scores+scan_lanes*vocab);
    auto * state=reinterpret_cast<unsigned *>(ids+k);
    auto * hist=state+4;
    auto * exact=reinterpret_cast<float *>(hist+256);
    const auto * packed=static_cast<const unsigned *>(dst->src[1]->data);
    const auto * scales=reinterpret_cast<const float *>(packed+size_t(vocab)*160);
    const auto * weights=static_cast<const uint16_t *>(dst->src[0]->data);
    auto stream=ctx.stream();
    if(batched) {
        for(int lane=0;lane<lanes;++lane)
            quant_query<<<1,256,0,stream>>>(static_cast<const float *>(dst->src[2]->data)+size_t(lane)*5120,query_words+lane*1280,qs+lane*2);
        if(lanes==2)scan_batch<2,4,4><<<(vocab+15)/16,128,0,stream>>>(packed,scales,query_words,qs,scores,vocab);
        else scan_batch<3,4,4><<<(vocab+15)/16,128,0,stream>>>(packed,scales,query_words,qs,scores,vocab);
    }
    for(int lane=0;lane<lanes;lane++) {
        auto *lane_scores=scores+(batched?size_t(lane)*vocab:0);
        const auto * q=static_cast<const float *>(dst->src[2]->data)+size_t(lane)*5120;
        if(!batched) {
            quant_query<<<1,256,0,stream>>>(q,query_words,qs);
            scan_dot<4,4><<<(vocab+15)/16,128,0,stream>>>(packed,scales,query_words,qs,lane_scores,vocab);
        }
        const float * bias = dst->src[3]
            ? static_cast<const float *>(dst->src[3]->data) + size_t(lane)*vocab : nullptr;
        if (bias) add_vocab_bias<<<(vocab+255)/256,256,0,stream>>>(lane_scores,bias,nullptr,vocab);
        init<<<1,256,0,stream>>>(state,hist,k);
        for(int shift=24;shift>=0;shift-=8) {
            histogram<<<128,256,0,stream>>>(lane_scores,state,hist,vocab,shift);
            threshold<<<1,256,0,stream>>>(state,hist,shift);
        }
        compact<<<(vocab+255)/256,256,0,stream>>>(lane_scores,ids,state,vocab,k);
        rerank<<<(k+7)/8,256,0,stream>>>(weights,q,ids,exact,k);
        if (bias) add_vocab_bias<<<(k+255)/256,256,0,stream>>>(exact,bias,ids,k);
        best_id<<<1,256,0,stream>>>(exact,ids,k,out+lane);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_ABORT("binary vocabulary lookup requires HIP");
#endif
}
