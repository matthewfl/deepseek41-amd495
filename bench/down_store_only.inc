// Diagnostic only: exact production store helper supplied by the preparation script.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#define CHECK(x) do { auto err=(x); if(err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err)); } while(0)
constexpr int Rows=49152,Dim=5120,Experts=384,Threads=256;
__host__ __device__ uint32_t value_bits(int ordered_row,int col) {
 return 0x3f000000u | ((uint32_t(ordered_row)*747796405u+uint32_t(col)*2891336453u)&0x7fffffu);
}
template<int BN,int WTN> __global__ void down_store_only(float*out,const int*dest,const int*bounds,const uint32_t*desc) {
 constexpr int BM=128,WTM=32,TM=2,TN=WTN/16,WAVES_M=4;
 __shared__ __align__(16) float scratch[8*256];
 const uint32_t d=desc[blockIdx.y]; if(d==UINT32_MAX)return;
 const int expert=d&65535,tile=d>>16,r0=bounds[expert]+tile*BN,count=bounds[expert+1]-r0;
 const int lane=threadIdx.x&31,wave=threadIdx.x>>5,wm=wave%WAVES_M,wn=wave/WAVES_M,m0=blockIdx.x*BM;
 float*stg=scratch+wave*256;
 // Same fragment iteration/store/barriers as production mmb_tile_gemm epilogue.
 #pragma unroll
 for(int i=0;i<TM;i++) {
  const int ml=wm*WTM+i*16;
  #pragma unroll
  for(int j=0;j<TN;j++) {
   const int nbase=wn*WTN+j*16;
   if(nbase<count) {
    v8f acc;
    #pragma unroll
    for(int e=0;e<8;e++)acc[e]=__uint_as_float(value_bits(r0+nbase+2*e+(lane>>4),m0+ml+(lane&15)));
    mmb_store_tile(acc,stg,out,nullptr,true,Dim,[&](int n){return n<count?dest[r0+n]:-1;},nbase,m0+ml,lane);
   } else {__syncthreads();__syncthreads();}
  }
 }
}
struct Device {void*p=nullptr;Device(size_t n){CHECK(hipMalloc(&p,n));}~Device(){hipFree(p);}};
template<class T>std::vector<T> read_array(const std::string&path,size_t count) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||size_t(f.tellg())!=count*sizeof(T))throw std::runtime_error("size "+path);
 std::vector<T>v(count);f.seekg(0);f.read((char*)v.data(),count*sizeof(T));if(!f)throw std::runtime_error("read "+path);return v;
}
static double elapsed(const std::function<void()>&fn,int reps) {
 hipEvent_t a,b;CHECK(hipEventCreate(&a));CHECK(hipEventCreate(&b));CHECK(hipEventRecord(a));
 for(int i=0;i<reps;i++)fn();CHECK(hipEventRecord(b));CHECK(hipEventSynchronize(b));float ms;CHECK(hipEventElapsedTime(&ms,a,b));
 CHECK(hipEventDestroy(a));CHECK(hipEventDestroy(b));return ms/reps;
}
int main(int argc,char**argv)try {
 setbuf(stdout,nullptr);if(argc<2||argc>3)throw std::runtime_error("snapshot [scatter|ordered], omitted=ABBA");
 const std::string path=argv[1],only=argc==3?argv[2]:"";
 if(!only.empty()&&only!="scatter"&&only!="ordered")throw std::runtime_error("unknown arm");
 auto bounds=read_array<int>(path+"/bounds.i32",Experts+1),dest=read_array<int>(path+"/ids-dst.i32",Rows);
 auto big=read_array<uint32_t>(path+"/desc-big.u32",769),small=read_array<uint32_t>(path+"/desc-small.u32",769);
 auto formats=read_array<uint8_t>(path+"/formats.u8",Experts);
 if(bounds.front()!=0||bounds.back()!=Rows||!std::is_sorted(bounds.begin(),bounds.end()))throw std::runtime_error("bounds");
 for(auto f:formats)if(f!=16)throw std::runtime_error("not compact");
 std::vector<int>inverse(Rows,-1),identity(Rows),coverage(Rows);
 for(int r=0;r<Rows;r++){if(dest[r]<0||dest[r]>=Rows||inverse[dest[r]]!=-1)throw std::runtime_error("dest not permutation");inverse[dest[r]]=r;identity[r]=r;}
 big.erase(std::remove(big.begin(),big.end(),UINT32_MAX),big.end());small.erase(std::remove(small.begin(),small.end(),UINT32_MAX),small.end());
 auto validate=[&](const auto&ds,int bn,bool isbig){for(auto d:ds){int e=d&65535,t=d>>16;if(e>=Experts||((bounds[e+1]-bounds[e]>=65)!=isbig))throw std::runtime_error("descriptor class");int first=bounds[e]+t*bn;if(first>=bounds[e+1])throw std::runtime_error("descriptor tail");for(int r=first;r<std::min(first+bn,bounds[e+1]);r++)if(++coverage[r]!=1)throw std::runtime_error("duplicate row");}};
 validate(big,128,true);validate(small,64,false);for(int c:coverage)if(c!=1)throw std::runtime_error("missing row");
 Device db(bounds.size()*4),dd(Rows*4),dg(big.size()*4),ds(small.size()*4),output(size_t(Rows)*Dim*4);
 CHECK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CHECK(hipMemcpy(dg.p,big.data(),big.size()*4,hipMemcpyHostToDevice));CHECK(hipMemcpy(ds.p,small.data(),small.size()*4,hipMemcpyHostToDevice));
 auto select=[&](bool ordered){CHECK(hipMemcpy(dd.p,ordered?identity.data():dest.data(),Rows*4,hipMemcpyHostToDevice));};
 auto launch=[&]{down_store_only<128,64><<<dim3(40,big.size()),Threads>>>((float*)output.p,(int*)dd.p,(int*)db.p,(uint32_t*)dg.p);down_store_only<64,32><<<dim3(40,small.size()),Threads>>>((float*)output.p,(int*)dd.p,(int*)db.p,(uint32_t*)ds.p);CHECK(hipGetLastError());};
 const size_t words=size_t(Rows)*Dim,chunk=8<<20;std::vector<uint32_t>host(std::min(chunk,words));
 for(int arm=0;arm<2;arm++) {
  const bool ordered=arm!=0;if(!only.empty()&&(ordered!=(only=="ordered")))continue;
  select(ordered);CHECK(hipMemset(output.p,0,words*4));launch();CHECK(hipDeviceSynchronize());uint64_t hash=0;
  for(size_t start=0;start<words;start+=chunk){size_t n=std::min(chunk,words-start);CHECK(hipMemcpy(host.data(),(uint32_t*)output.p+start,n*4,hipMemcpyDeviceToHost));for(size_t i=0;i<n;i++){size_t index=start+i;int row=index/Dim,col=index%Dim;auto expected=value_bits(ordered?row:inverse[row],col);if(host[i]!=expected)throw std::runtime_error("full output mismatch");hash+=uint64_t(host[i])*(index+1);}}
  printf("CHECK arm%s words%zu logical_bytes%zu finite_nonzero1 CPU_expected_bitexact1 hash%llu\n",ordered?"ordered":"scatter",words,words*4,(unsigned long long)hash);
 }
 if(only.empty())for(int round=0;round<4;round++)for(int j=0;j<2;j++){bool ordered=((j+round)&1);select(ordered);launch();CHECK(hipDeviceSynchronize());double ms=elapsed(launch,8);printf("TIMING round%d arm%s ms%.9g\n",round,ordered?"ordered":"scatter",ms);}
 hipFuncAttributes a{},b{};CHECK(hipFuncGetAttributes(&a,(const void*)down_store_only<128,64>));CHECK(hipFuncGetAttributes(&b,(const void*)down_store_only<64,32>));
 printf("SCOPE logical_bytes%zu big%zu small%zu M5120 routes49152 store_helper_exact1 epilogue_only1 weights_none1 LDS_only_stage_not_full_matrix1 regs%d,%d LDS%zu,%zu PASS\n",words*4,big.size(),small.size(),a.numRegs,b.numRegs,a.sharedSizeBytes,b.sharedSizeBytes);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
