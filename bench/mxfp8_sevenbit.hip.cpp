#include "mxfp8.cuh"
#include "dequantize.cuh"
#include <climits>
#include <cstdlib>

static constexpr int MXFP8_MMV_WARPS = 4;   // rows per thread block, one 32-lane warp per row

// Lane l of a row's warp owns codes [8l, 8l+8) of every 256-weight block (scale group l/4):
// one coalesced 256-byte code read per block, and 2 float4 activation reads per column.
template <int ncols, int rows = MXFP8_MMV_WARPS, bool uniform = false>
static __global__ void __launch_bounds__(32*rows) mul_mat_vec_mxfp8(
        const block_mxfp8 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblocks, const int nrows, const int64_t stride_row_x,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    const int lane = threadIdx.x;
    const int raw_row=blockIdx.x*rows+threadIdx.y;
    const int row=uniform?int(__builtin_amdgcn_readfirstlane(unsigned(raw_row))):raw_row;
    if (row >= nrows) {
        return;
    }
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    x   += (sample/sample_ratio)*stride_sample_x + (channel/channel_ratio)*stride_channel_x + row*stride_row_x;
    y   += sample*stride_sample_y + channel*stride_channel_y + 8*lane;
    dst += sample*stride_sample_dst + channel*stride_channel_dst + row;

    float acc[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        acc[j] = 0.0f;
    }
// gfx1151's two-block unroll schedules the four/five-column specializations
// poorly (less dual-FMA issue), despite no register spills. One-block
// scheduling preserves each column's FMA order. Wider requests retain the
// original schedule until separately measured.
#if defined(__gfx1151__)
#pragma unroll (ncols == 4 || (ncols == 5 && rows == 2) ? 1 : 2)
#else
#pragma unroll 2
#endif
    for (int ib = 0; ib < nblocks; ++ib) {
        const uint2 q = ((const uint2 *) x[ib].qs)[lane];
        const float d = mxfp8_scale(x[ib].e[lane/4]);
        float w[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = mxfp8_value((q.x >> (8*k)) & 0xff) * d;
            w[k + 4] = mxfp8_value((q.y >> (8*k)) & 0xff) * d;
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float4 a = *(const float4 *) (y + j*stride_col_y + ib*QK_MXFP8);
            const float4 b = *(const float4 *) (y + j*stride_col_y + ib*QK_MXFP8 + 4);
            float s = acc[j];
            s = fmaf(w[0], a.x, s); s = fmaf(w[1], a.y, s); s = fmaf(w[2], a.z, s); s = fmaf(w[3], a.w, s);
            s = fmaf(w[4], b.x, s); s = fmaf(w[5], b.y, s); s = fmaf(w[6], b.z, s); s = fmaf(w[7], b.w, s);
            acc[j] = s;
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        acc[j] = warp_reduce_sum<32>(acc[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            dst[j*stride_col_dst] = acc[j];
        }
    }
}


template <int ncols, int rows = MXFP8_MMV_WARPS, bool uniform = false>
static __global__ void __launch_bounds__(32*rows) mul_mat_vec_seven(
        const uint8_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblocks, const int nrows, const int64_t stride_row_x,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst, const uint32_t*offsets,const uint8_t*exceptions,const uint8_t*dict) {
    const int lane = threadIdx.x;
    const int raw_row=blockIdx.x*rows+threadIdx.y;
    const int row=uniform?int(__builtin_amdgcn_readfirstlane(unsigned(raw_row))):raw_row;
    if (row >= nrows) {
        return;
    }
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    x += size_t(row)*nblocks*232;
    y   += sample*stride_sample_y + channel*stride_channel_y + 8*lane;
    dst += sample*stride_sample_dst + channel*stride_channel_dst + row;

    float acc[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        acc[j] = 0.0f;
    }
// gfx1151's two-block unroll schedules the four/five-column specializations
// poorly (less dual-FMA issue), despite no register spills. One-block
// scheduling preserves each column's FMA order. Wider requests retain the
// original schedule until separately measured.
#if defined(__gfx1151__)
#pragma unroll (ncols == 4 || (ncols == 5 && rows == 2) ? 1 : 2)
#else
#pragma unroll 2
#endif
    for (int ib = 0; ib < nblocks; ++ib) {
        const uint8_t*block=x+ib*232;
        const uint8_t*p=block+8+lane*7;
        uint64_t packed=0;
        #pragma unroll
        for(int t=0;t<7;++t)packed|=uint64_t(p[t])<<(8*t);
        unsigned codes[8];int count=0;
        #pragma unroll
        for(int t=0;t<8;++t){codes[t]=(packed>>(7*t))&127;count+=codes[t]==127;}
        int scan=count;
        #pragma unroll
        for(int delta=1;delta<32;delta*=2){int v=__shfl_up(scan,delta,32);if(lane>=delta)scan+=v;}
        unsigned at=offsets[size_t(row)*nblocks+ib]+scan-count;
        uint2 q={0,0};
        #pragma unroll
        for(int t=0;t<8;++t){unsigned v=codes[t]==127?exceptions[at++]:dict[codes[t]];if(t<4)q.x|=v<<(8*t);else q.y|=v<<(8*(t-4));}
        const float d = mxfp8_scale(block[lane/4]);
        float w[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = mxfp8_value((q.x >> (8*k)) & 0xff) * d;
            w[k + 4] = mxfp8_value((q.y >> (8*k)) & 0xff) * d;
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float4 a = *(const float4 *) (y + j*stride_col_y + ib*QK_MXFP8);
            const float4 b = *(const float4 *) (y + j*stride_col_y + ib*QK_MXFP8 + 4);
            float s = acc[j];
            s = fmaf(w[0], a.x, s); s = fmaf(w[1], a.y, s); s = fmaf(w[2], a.z, s); s = fmaf(w[3], a.w, s);
            s = fmaf(w[4], b.x, s); s = fmaf(w[5], b.y, s); s = fmaf(w[6], b.z, s); s = fmaf(w[7], b.w, s);
            acc[j] = s;
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        acc[j] = warp_reduce_sum<32>(acc[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            dst[j*stride_col_dst] = acc[j];
        }
    }
}


#include <vector>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstring>
#include <cassert>
#define OK(x) do { auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
__global__ void pressure(float*p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=p[i]*1.000001f+1;}
template<int Q,bool U> void launch(block_mxfp8*w,float*x,float*y,int k,int n,int groups,bool perm){
 mul_mat_vec_mxfp8<Q,4,U><<<dim3((n+3)/4,groups),dim3(32,4)>>>(w,x,y,k/256,n,k/256,perm?k*groups:k,n,1,int64_t(n)*k/256,perm?k:k*Q,int64_t(n)*Q,1,0,0,0);
}

#include <fstream>
int main(int argc,char**argv){assert(argc==2);constexpr int K=1280,N=32768;size_t nb=size_t(K/256)*N;
 std::vector<block_mxfp8>sample(512),w(nb);std::ifstream f(argv[1],std::ios::binary);assert(f.read((char*)sample.data(),sample.size()*264));
 size_t hist[256]={};for(auto&b:sample)for(auto c:b.qs)hist[c]++;
 std::vector<int>order(256);for(int i=0;i<256;++i)order[i]=i;std::sort(order.begin(),order.end(),[&](int a,int b){return hist[a]>hist[b];});
 uint8_t dict[127],map[256];memset(map,127,256);for(int i=0;i<127;++i){dict[i]=order[i];map[order[i]]=i;}
 std::vector<uint8_t>packed(nb*232),exc;std::vector<uint32_t>off(nb);
 for(size_t i=0;i<nb;++i){w[i]=sample[i%512];auto*p=packed.data()+i*232;memcpy(p,w[i].e,8);off[i]=exc.size();
 for(int lane=0;lane<32;++lane){uint64_t word=0;for(int t=0;t<8;++t){uint8_t v=w[i].qs[lane*8+t],c=map[v];word|=uint64_t(c)<<(7*t);if(c==127)exc.push_back(v);}for(int t=0;t<7;++t)p[8+lane*7+t]=word>>(8*t);}}
 block_mxfp8*dw;uint8_t*dp,*de,*dd;uint32_t*doo;float*dx,*dy,*flush;
 OK(hipMalloc(&dw,w.size()*264));OK(hipMemcpy(dw,w.data(),w.size()*264,hipMemcpyHostToDevice));
 OK(hipMalloc(&dp,packed.size()));OK(hipMemcpy(dp,packed.data(),packed.size(),hipMemcpyHostToDevice));
 OK(hipMalloc(&de,exc.size()));OK(hipMemcpy(de,exc.data(),exc.size(),hipMemcpyHostToDevice));
 OK(hipMalloc(&dd,127));OK(hipMemcpy(dd,dict,127,hipMemcpyHostToDevice));OK(hipMalloc(&doo,off.size()*4));OK(hipMemcpy(doo,off.data(),off.size()*4,hipMemcpyHostToDevice));
 std::vector<float>x(K*3);for(size_t i=0;i<x.size();++i)x[i]=sinf(float(i)*.073f);OK(hipMalloc(&dx,x.size()*4));OK(hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice));OK(hipMalloc(&dy,N*3*4));OK(hipMalloc(&flush,128<<20));OK(hipMemset(flush,0,128<<20));
 for(int q:{2,3}){auto run=[&](bool compressed){
 #define ARGS K/256,N,K/256,K,N,1,0,0,0,1,0,0,0
 if(q==2){if(compressed)mul_mat_vec_seven<2><<<N/4,dim3(32,4)>>>(dp,dx,dy,ARGS,doo,de,dd);else mul_mat_vec_mxfp8<2><<<N/4,dim3(32,4)>>>(dw,dx,dy,ARGS);}else{if(compressed)mul_mat_vec_seven<3><<<N/4,dim3(32,4)>>>(dp,dx,dy,ARGS,doo,de,dd);else mul_mat_vec_mxfp8<3><<<N/4,dim3(32,4)>>>(dw,dx,dy,ARGS);}};
 std::vector<float>a(N*q),b(N*q);run(false);OK(hipMemcpy(a.data(),dy,a.size()*4,hipMemcpyDeviceToHost));run(true);OK(hipMemcpy(b.data(),dy,b.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(a.data(),b.data(),a.size()*4));
 std::vector<float>times[2];hipEvent_t begin,end;OK(hipEventCreate(&begin));OK(hipEventCreate(&end));for(int rep=0;rep<35;++rep)for(int j=0;j<2;++j){bool c=(rep+j)%2;pressure<<<(128<<20)/4/256,256>>>(flush,(128<<20)/4);OK(hipEventRecord(begin));run(c);OK(hipEventRecord(end));OK(hipEventSynchronize(end));float ms;OK(hipEventElapsedTime(&ms,begin,end));if(rep>=4)times[c].push_back(ms);}for(auto&t:times)std::sort(t.begin(),t.end());printf("{\"q\":%d,\"native_bytes\":%zu,\"compressed_bytes\":%zu,\"exceptions\":%zu,\"native_ms\":%.9f,\"sevenbit_ms\":%.9f,\"bitexact\":true}\n",q,w.size()*264,packed.size()+exc.size()+off.size()*4+127,exc.size(),times[0][15],times[1][15]);fflush(stdout);}
}
