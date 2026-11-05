// Appended to a private unmodified production mmb.cu. Same kernel, every arm.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
#include <dlfcn.h>
#define WS_CK(x) do{auto result=(x);if(result!=hipSuccess)throw std::runtime_error(hipGetErrorString(result));}while(0)
struct WsAllocation {void*p=nullptr;explicit WsAllocation(size_t n){WS_CK(hipMalloc(&p,n));}~WsAllocation(){hipFree(p);}};
__device__ uint32_t ws_hash(uint32_t x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;return x^(x>>16);}
__global__ void ws_fill_iq2(uint16_t*out,size_t words,uint32_t seed){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=words)return;
 // Every 66B block has a finite small binary16 scale, followed by valid IQ2 bits.
 out[i]=(i%33==0)?uint16_t(0x1000+(ws_hash(uint32_t(i/33)^seed)&127)):uint16_t(ws_hash(uint32_t(i)^seed));
}
__global__ void ws_fill_x(uint16_t*out,size_t words){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=words)return;
 uint32_t h=ws_hash(uint32_t(i%5120)+495);out[i]=uint16_t(0x3d80|(h&127)|((h>>16)&0x8000));
}
struct WsMarkers {
 void*library=nullptr;int(*push)(const char*)=nullptr;int(*pop)()=nullptr;int(*resume)(uint64_t)=nullptr;int(*pause)(uint64_t)=nullptr;
 explicit WsMarkers(bool required){if(!required)return;
  library=dlopen("librocprofiler-sdk-roctx.so",RTLD_NOW|RTLD_GLOBAL);if(!library)throw std::runtime_error("profile requires SDK ROCTX library");
  push=reinterpret_cast<decltype(push)>(dlsym(library,"roctxRangePushA"));pop=reinterpret_cast<decltype(pop)>(dlsym(library,"roctxRangePop"));
  resume=reinterpret_cast<decltype(resume)>(dlsym(library,"roctxProfilerResume"));pause=reinterpret_cast<decltype(pause)>(dlsym(library,"roctxProfilerPause"));
  if(!push||!pop||!resume||!pause)throw std::runtime_error("missing SDK ROCTX control symbols");pause(0);
 }
};
int main(int argc,char**argv)try{
 const bool profile=argc==2&&!std::strcmp(argv[1],"--profile");WsMarkers markers(profile);
 constexpr int E=336,K=5120,M=2304,T=8192,R=6,ROWS=49152;
 const size_t expert_bytes=size_t(M)*(K/256)*66,weight_bytes=expert_bytes*E;
 const size_t output_words=size_t(ROWS)*M;
 WsAllocation gate(weight_bytes),up(weight_bytes),input(size_t(T)*K*2),output(output_words*2);
 for(int p=0;p<2;++p){auto*target=static_cast<uint16_t*>(p?up.p:gate.p);size_t words=weight_bytes/2;
  ws_fill_iq2<<<(words+255)/256,256>>>(target,words,495+p*997);}
 ws_fill_x<<<(size_t(T)*K+255)/256,256>>>(static_cast<uint16_t*>(input.p),size_t(T)*K);
 WS_CK(hipGetLastError());WS_CK(hipDeviceSynchronize());
 std::vector<std::vector<std::pair<int,int>>> selected(E);
 // Same four2048 uniform roster and original48..383 compact expert identities.
 for(int s=0;s<4;++s)for(int t=0;t<2048;++t)for(int r=0;r<R;++r){
  const int e=(t*6+r+s*17)%384;if(e>=48)selected[e-48].emplace_back(s*2048+t,(s*2048+t)*R+r);}
 std::vector<int> bounds(1,0),src,dst;std::vector<uint32_t> desc;
 for(int e=0;e<E;++e){if(selected[e].size()!=128)throw std::runtime_error("uniform128 expert count");
  for(auto [token,route]:selected[e]){src.push_back(token);dst.push_back(route);}bounds.push_back(src.size());desc.push_back(uint32_t(e));}
 if(src.size()!=43008)throw std::runtime_error("compactroute count");std::vector<int> zero(src.size(),0);
 WsAllocation ids(src.size()*4),dest(dst.size()*4),bound(bounds.size()*4),descriptors(desc.size()*4);
 WS_CK(hipMemcpy(dest.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));WS_CK(hipMemcpy(bound.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));WS_CK(hipMemcpy(descriptors.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));
 auto select=[&](bool resident){const auto&v=resident?zero:src;WS_CK(hipMemcpy(ids.p,v.data(),v.size()*4,hipMemcpyHostToDevice));};
 auto launch=[&]{mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(M/128,desc.size()),MMB_NT>>>(
  static_cast<uint8_t*>(gate.p),static_cast<uint8_t*>(up.p),nullptr,nullptr,expert_bytes,static_cast<uint16_t*>(input.p),nullptr,static_cast<uint16_t*>(output.p),false,
  static_cast<int*>(ids.p),static_cast<int*>(dest.p),static_cast<int*>(bound.p),static_cast<uint32_t*>(descriptors.p),M,K,10.f);WS_CK(hipGetLastError());};
 std::vector<uint16_t> expected(output_words),actual(output_words);uint64_t checksum=0;size_t nonzero=0;
 for(int mode=0;mode<2;++mode){select(mode);WS_CK(hipMemset(output.p,0,output_words*2));launch();WS_CK(hipDeviceSynchronize());
  auto&v=mode?actual:expected;WS_CK(hipMemcpy(v.data(),output.p,output_words*2,hipMemcpyDeviceToHost));
  for(uint16_t bits:v){if((bits&0x7f80)==0x7f80)throw std::runtime_error("nonfinite hidden BF16");}
  if(mode&&actual!=expected)throw std::runtime_error("hidden full BF16 bytes differ");}
 for(size_t i=0;i<expected.size();++i){checksum+=uint64_t(expected[i])*(i+1);nonzero+=(expected[i]&0x7fff)!=0;}
 if(!nonzero)throw std::runtime_error("all zero hidden");
 hipPointerAttribute_t attrs{};WS_CK(hipPointerGetAttributes(&attrs,input.p));
 printf("SCOPE experts=original48..383 count336 routes43008 count_each128 K5120 M2304 BM128 BN128 grid18x336 threads256 same_kernel_and_all_argument_pointers1 only_ids_src_contents_change1 weights_bytes%zu input_allocation_bytes%zu output_checked_bytes%zu bf16_bitexact1 finite1 nonzero%zu checksum%llu input_memoryType%d input_isManaged%d\n",weight_bytes*2,size_t(T)*K*2,output_words*2,nonzero,(unsigned long long)checksum,int(attrs.type),int(attrs.isManaged));fflush(stdout);
 if(profile){
  // Exactly two selected dispatches in fixed A/B order, matched by ordinal+marker.
  for(int mode=0;mode<2;++mode){select(mode);const char*label=mode?"activation_ws arm=B resident_row0 ordinal=1":"activation_ws arm=A scattered ordinal=0";
   markers.push(label);markers.resume(0);launch();WS_CK(hipDeviceSynchronize());markers.pause(0);markers.pop();}
 }else{
  hipEvent_t a,b;WS_CK(hipEventCreate(&a));WS_CK(hipEventCreate(&b));
  for(int window=0;window<8;++window){bool resident=(window%4==1||window%4==2);select(resident);launch();WS_CK(hipDeviceSynchronize());
   float elapsed=0;int repetitions=0;auto wall=std::chrono::steady_clock::now();
   while(elapsed<300&&repetitions<32){WS_CK(hipEventRecord(a));launch();WS_CK(hipEventRecord(b));WS_CK(hipEventSynchronize(b));float ms;WS_CK(hipEventElapsedTime(&ms,a,b));elapsed+=ms;++repetitions;}
   printf("TIMING window%d arm%s repetitions%d total_event_ms%.9g mean_ms%.9g wall_ms%.9g\n",window,resident?"B_resident":"A_scattered",repetitions,elapsed,elapsed/repetitions,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall).count());fflush(stdout);
  }
  WS_CK(hipEventDestroy(a));WS_CK(hipEventDestroy(b));
 }
 return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
