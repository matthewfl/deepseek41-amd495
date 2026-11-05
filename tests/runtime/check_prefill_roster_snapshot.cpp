#include "deepseek4/prefill_roster_snapshot.h"
#include <cassert>
using namespace luce::common;
int main(){
 std::vector<int32_t> ids{0,1,0,2,0,1,0,2,0,1,0,2};
 std::vector<uint8_t> formats{4,16,16};std::vector<int32_t> bounds{0,6,9,12};
 auto ok=validate_prefill_roster(6,2,3,65,ids,formats,bounds,{UINT32_MAX},{0,1,2,UINT32_MAX});assert(ok.counts==std::vector<int32_t>({6,3,3})&&ok.valid_big==0&&ok.valid_small==3);
 auto fails=[&](auto fn){bool rejected=false;try{fn();}catch(const std::runtime_error&){rejected=true;}assert(rejected);};
 fails([&]{validate_prefill_roster(7,2,3,65,ids,formats,bounds,{},{});});
 auto badids=ids;badids[1]=0;fails([&]{validate_prefill_roster(6,2,3,65,badids,formats,bounds,{},{});});
 auto badfmt=formats;badfmt[1]=0;fails([&]{validate_prefill_roster(6,2,3,65,ids,badfmt,bounds,{},{});});
 fails([&]{validate_prefill_roster(6,2,3,65,ids,formats,bounds,{}, {0,2,1});});
 fails([&]{validate_prefill_roster(6,2,3,65,ids,formats,bounds,{}, {0,UINT32_MAX,1,2});});
 std::vector<int32_t> many(130,0);std::vector<uint8_t> f{16};auto large=validate_prefill_roster(130,1,1,65,many,f,{0,130},{0,1u<<16,UINT32_MAX},{UINT32_MAX});assert(large.valid_big==2);
}
