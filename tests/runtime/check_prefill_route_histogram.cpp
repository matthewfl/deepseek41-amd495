#include "deepseek4/prefill_route_histogram.h"
#include <cassert>
using namespace luce::common;
int main(){
 assert(prefill_histogram_band(65535)==-1&&prefill_histogram_band(65536)==0&&prefill_histogram_band(67583)==0&&prefill_histogram_band(67584)==-1);
 assert(prefill_histogram_band(126976)==1&&prefill_histogram_band(129023)==1&&prefill_histogram_band(129024)==2&&prefill_histogram_band(131071)==2&&prefill_histogram_band(131072)==-1);
 PrefillHistogramClaims claims;for(int layer=0;layer<40;layer++)for(int band=0;band<3;band++){assert(claims.claim(layer,band));assert(!claims.claim(layer,band));}
 std::vector<int32_t>b{0,12,18,24,30,36,36};std::vector<uint8_t>f{4,16,16,4,16,16};auto ok=validate_prefill_histogram(6,6,6,b,f);assert(ok.total==36&&ok.native==18&&ok.compact==18&&ok.counts[5]==0);
 auto fail=[](auto fn){bool caught=false;try{fn();}catch(const std::runtime_error&){caught=true;}assert(caught);};
 fail([&]{auto x=b;x[2]=11;validate_prefill_histogram(6,6,6,x,f);});fail([&]{auto x=b;x.back()=35;validate_prefill_histogram(6,6,6,x,f);});fail([&]{auto x=f;x[0]=0;validate_prefill_histogram(6,6,6,b,x);});fail([&]{validate_prefill_histogram(6,5,6,b,f);});
 assert(!prefill_histogram_overlap(100,20,120,4));assert(prefill_histogram_overlap(100,20,119,4));assert(prefill_histogram_overlap(100,20,104,4));assert(!prefill_histogram_overlap(100,0,100,4));fail([&]{prefill_histogram_overlap(UINTPTR_MAX-1,3,10,2);});
 // Disabled hook must accept null graph/owners without any backend interaction.
 unsetenv("LUCE_DS41_PREFILL_ROUTE_HIST_DIR");dump_prefill_route_histogram(nullptr,nullptr,0,65536,0,{},nullptr,0);
}
