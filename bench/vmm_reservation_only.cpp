#include <hip/hip_runtime.h>
#include <array>
#include <cstdio>
#include <vector>
#include <stdexcept>
#define H(x) do{auto s=(x);if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}while(0)
struct Reservation{void*p;size_t n;};
int main()try{H(hipSetDevice(0));std::vector<Reservation> live;const std::array<size_t,3> group={6082560,6082560,7741440};for(int l=0;l<40;l++){std::array<void*,3>b{};for(int p=0;p<3;p++)H(hipMemAddressReserve(&b[p],group[p]*192,0,nullptr,0));for(int p=0;p<3;p++)H(hipMemAddressFree(b[p],group[p]*192));for(int e=0;e<192;e++)for(int p=0;p<3;p++){void*w=(char*)b[p]+e*group[p],*a=nullptr;H(hipMemAddressReserve(&a,group[p],0,w,0));live.push_back({a,group[p]});if(a!=w){std::printf("MISMATCH layer=%d group=%d projection=%d wanted=%p actual=%p bytes=%zu\n",l,e,p,w,a,group[p]);fflush(stdout);for(auto r:live)hipMemAddressFree(r.p,r.n);return 2;}}std::printf("LAYER %d reservations=%zu\n",l,live.size());fflush(stdout);}for(auto r:live)H(hipMemAddressFree(r.p,r.n));std::puts("PASS layers40 experts384 group2 payload_bytes=0 kernels=0");return 0;}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
