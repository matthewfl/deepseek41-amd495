// Diagnostic variants of production MXFP8 kernel; no production dispatch changes.
#include "mxfp8.cuh"
#include "dequantize.cuh"
#include <climits>
#include <cstdlib>

static constexpr int MXFP8_MMV_WARPS = 4;   // rows per thread block, one 32-lane warp per row

// Lane l of a row's warp owns codes [8l, 8l+8) of every 256-weight block (scale group l/4):
// one coalesced 256-byte code read per block, and 2 float4 activation reads per column.
template <int ncols, int rows = MXFP8_MMV_WARPS, int k_unroll = 1>
static __global__ void __launch_bounds__(32*rows) mul_mat_vec_mxfp8(
        const block_mxfp8 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int nblocks, const int nrows, const int64_t stride_row_x,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    const int lane = threadIdx.x;
    const int row  = blockIdx.x*rows + threadIdx.y;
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
#pragma unroll k_unroll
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


#include <vector>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstring>
#include <cassert>
#define OK(x) do { auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
__global__ void pressure(float*p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=p[i]*1.000001f+1;}
template<int R,int U> void launch(block_mxfp8*w,float*x,float*y,int k,int n){
 mul_mat_vec_mxfp8<4,R,U><<<dim3((n+R-1)/R),dim3(32,R)>>>(w,x,y,k/256,n,k/256,k,n,1,0,0,0,1,0,0,0);
}
int main(){
 struct S{const char*name;int k,n;};
 float*flush;OK(hipMalloc(&flush,128<<20));OK(hipMemset(flush,0,128<<20));
 for(auto sh:{S{"q_a",5120,1280},S{"q_b",1280,32768},S{"out_b",8192,5120}}){
 size_t nw=size_t(sh.k/256)*sh.n,ny=size_t(sh.n)*4;
 std::vector<block_mxfp8>w(nw);std::mt19937 rng(4951017);
 for(auto &b:w){for(auto&e:b.e)e=119+rng()%5;for(auto&v:b.qs)v=rng()%240;}
 std::vector<float>x(size_t(sh.k)*4);for(auto&v:x)v=(int(rng()%20001)-10000)*.00001f;
 block_mxfp8*dw;float*dx,*dy;OK(hipMalloc(&dw,nw*sizeof(w[0])));OK(hipMalloc(&dx,x.size()*4));OK(hipMalloc(&dy,ny*4));OK(hipMemcpy(dw,w.data(),nw*sizeof(w[0]),hipMemcpyHostToDevice));OK(hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice));
 auto run=[&](int v){switch(v){case 0:launch<4,1>(dw,dx,dy,sh.k,sh.n);break;case 1:launch<4,2>(dw,dx,dy,sh.k,sh.n);break;case 2:launch<4,4>(dw,dx,dy,sh.k,sh.n);break;case 3:launch<2,1>(dw,dx,dy,sh.k,sh.n);break;case 4:launch<8,1>(dw,dx,dy,sh.k,sh.n);break;}OK(hipGetLastError());};
 std::vector<float>a(ny),b(ny);run(0);OK(hipMemcpy(a.data(),dy,ny*4,hipMemcpyDeviceToHost));
 for(int v=1;v<5;++v){run(v);OK(hipMemcpy(b.data(),dy,ny*4,hipMemcpyDeviceToHost));for(float z:b)assert(std::isfinite(z));assert(memcmp(a.data(),b.data(),ny*4)==0);}
 for(bool cold:{false,true}){std::vector<float> ts[5];hipEvent_t start,end;OK(hipEventCreate(&start));OK(hipEventCreate(&end));for(int rep=0;rep<15;++rep)for(int j=0;j<5;++j){int v=(rep+j)%5;if(cold)pressure<<<(128<<20)/4/256,256>>>(flush,(128<<20)/4);OK(hipEventRecord(start));run(v);OK(hipEventRecord(end));OK(hipEventSynchronize(end));float ms;OK(hipEventElapsedTime(&ms,start,end));if(rep>=4)ts[v].push_back(ms);}for(int v=0;v<5;++v){auto&t=ts[v];std::sort(t.begin(),t.end());printf("shape=%s q=4 cold=%d variant=%d ms=%.9f bitexact=1\n",sh.name,int(cold),v,t[t.size()/2]);}fflush(stdout);OK(hipEventDestroy(start));OK(hipEventDestroy(end));}
 OK(hipFree(dw));OK(hipFree(dx));OK(hipFree(dy));
 }OK(hipFree(flush));}
