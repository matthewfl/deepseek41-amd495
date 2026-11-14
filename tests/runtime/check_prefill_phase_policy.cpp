#include "deepseek4/prefill_phase_arena_policy.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include <cassert>
#include <cstdio>
#include <array>
using namespace luce::common;
int main(){
 for(int quantum:{12,64,1024,8192})for(int prefix:{12,65,128,257,8193,73727}) {
   int position=0;
   while(position<prefix) {
     int next=ds41_prefill_quantum_endpoint(position,prefix,quantum);
     assert(next>position && next<=prefix && next-position>=6 && next-position<=quantum);
     position=next;
   }
 }
    for (auto triple : {std::array<int,3>{-1,20,64}, {20,20,64}, {20,21,64}, {0,20,11}}) {
        bool rejected=false;
        try {(void)ds41_prefill_quantum_endpoint(triple[0],triple[1],triple[2]);}
        catch(const std::invalid_argument &) {rejected=true;}
        assert(rejected);
    }

    for(const char *key:{"LUCE_DS41_PREFILL_SHARED_ARENA","LUCE_DS41_HC_POST_INPLACE",
            "LUCE_DS41_HC_POST_BORROW_BOUNDARY","LUCE_DS41_HC_PRE_BORROW_INPUT",
            "LUCE_DS4_ENGRAM_DEVICE","LUCE_DS41_MONOLITHIC_PREFILL_FLASH",
            "LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL"})setenv(key,"1",1);
    assert(prefill_canonical_phase_policy());setenv("LUCE_DS41_HC_POST_BORROW_BOUNDARY","0",1);
    assert(!prefill_canonical_phase_policy());setenv("LUCE_DS41_HC_POST_BORROW_BOUNDARY","1",1);
    int calls=0;
    auto measure=[&](int rows){++calls;return rows==2048?size_t(100):size_t(60);};
    auto s=select_prefill_phase_rows(2048,100,measure);assert(s.rows==2048&&s.peak==100&&calls==1);
    calls=0;s=select_prefill_phase_rows(2048,99,measure);assert(s.rows==1024&&s.peak==60&&calls==2);
    calls=0;s=select_prefill_phase_rows(2048,59,measure);assert(!s.rows&&!s.peak&&calls==2);
    calls=0;s=select_prefill_phase_rows(2048,0,measure);assert(!s.rows&&calls==0);
    calls=0;s=select_prefill_phase_rows(1024,59,measure);assert(!s.rows&&calls==1);
    s=select_prefill_phase_rows(2048,100,[](int){return size_t(0);});assert(!s.rows);
    PrefillPhaseCache cache;cache.store("old",true,{2048,100});
    cache.store("oversized-failed",false,{0,0});
    PrefillPhaseSelection hit;assert(cache.lookup("old",true,hit)&&hit.rows==2048&&hit.peak==100);
    assert(!cache.lookup("old",false,hit));
    cache.store("failed",true,{});assert(cache.lookup("failed",true,hit)&&!hit.rows&&!hit.peak);
    assert(prefill_canonical_phase_native_bytes(500,200,150)==450);
    for(auto values:{std::pair<size_t,size_t>{0,0},{200,201}}){bool rejected=false;
        try{(void)prefill_canonical_phase_native_bytes(500,values.first,values.second);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
    std::puts("PASS exact shared-arena policy selection, 2048->1024->ordinary, equality and invalid-credit guards");
}
