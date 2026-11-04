// Actual production MXFP8 kernel, wider-column diagnostic. No serving dispatch change.
#include "ggml-cuda/mxfp8.cu"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { auto e=(x); if(e!=hipSuccess){std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,hipGetErrorString(e));std::abort();} } while(0)
__global__ void evict_mxfp8(float *p,int n) {int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=p[i]*1.000001f+1.f;}
template<int Q,int Rows=4> void columns(block_mxfp8 *w,float *x,float *y,int k,int n) {
    mul_mat_vec_mxfp8<Q,Rows><<<dim3((n+Rows-1)/Rows),dim3(32,Rows)>>>(
        w,x,y,k/256,n,k/256,k,n,1,0,0,0,1,0,0,0);
}
int main() {
    constexpr int q=12, flush_bytes=64<<20;
    float *flush;CK(hipMalloc(&flush,flush_bytes));CK(hipMemset(flush,0,flush_bytes));
    struct Shape {const char *name;int k,n;};
    for(auto shape:{Shape{"q_a",5120,1280},Shape{"q_b",1280,32768},Shape{"out_b",8192,5120},Shape{"shared_up",5120,2304}}) {
        const int k=shape.k,n=shape.n;
        std::mt19937 random(4951017);
        std::vector<block_mxfp8> host_weights(size_t(k/256)*n);
        for(auto &block:host_weights){for(auto &e:block.e)e=119+random()%5;for(auto &v:block.qs)v=random()%240;}
        std::vector<float> input(size_t(k)*q), gold(size_t(n)*q), actual(gold.size());
        for(auto &v:input)v=(int(random()%20001)-10000)*.00001f;
        block_mxfp8 *w;float *x,*y;
        CK(hipMalloc(&w,host_weights.size()*sizeof(block_mxfp8)));
        CK(hipMalloc(&x,input.size()*4));CK(hipMalloc(&y,gold.size()*4));
        CK(hipMemcpy(w,host_weights.data(),host_weights.size()*sizeof(block_mxfp8),hipMemcpyHostToDevice));
        CK(hipMemcpy(x,input.data(),input.size()*4,hipMemcpyHostToDevice));
        for(int col=0;col<q;++col)columns<1>(w,x+col*k,y+col*n,k,n);
        CK(hipMemcpy(gold.data(),y,gold.size()*4,hipMemcpyDeviceToHost));
        auto run=[&](int variant){
            if(variant==0)for(int col=0;col<q;col+=4)columns<4>(w,x+col*k,y+col*n,k,n);
            if(variant==1)columns<12>(w,x,y,k,n);
            if(variant==2)columns<12,2>(w,x,y,k,n);
            if(variant==3){columns<8>(w,x,y,k,n);columns<4>(w,x+8*k,y+8*n,k,n);}
            CK(hipGetLastError());
        };
        for(int variant=0;variant<4;++variant){run(variant);CK(hipMemcpy(actual.data(),y,actual.size()*4,hipMemcpyDeviceToHost));assert(actual==gold);}
        hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));
        for(bool cold:{false,true}){
            std::vector<float> times[4];
            for(int repeat=0;repeat<15;++repeat)for(int j=0;j<4;++j){
                const int variant=(repeat+j)%4;
                if(cold)evict_mxfp8<<<flush_bytes/4/256,256>>>(flush,flush_bytes/4);
                CK(hipEventRecord(a));run(variant);CK(hipEventRecord(b));CK(hipEventSynchronize(b));
                float ms;CK(hipEventElapsedTime(&ms,a,b));if(repeat>=4)times[variant].push_back(ms);
            }
            for(int variant=0;variant<4;++variant){auto &t=times[variant];std::sort(t.begin(),t.end());std::printf("shape=%s q=12 cold=%d variant=%d ms=%.6f bitexact_q1=1\n",shape.name,int(cold),variant,t[t.size()/2]);}
            std::fflush(stdout);
        }
        CK(hipEventDestroy(a));CK(hipEventDestroy(b));CK(hipFree(w));CK(hipFree(x));CK(hipFree(y));
    }
    CK(hipFree(flush));
}
