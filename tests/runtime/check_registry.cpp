#include "deepseek4/adaptive_expert_registry.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
using luce::deepseek4::AdaptiveExpertRegistry;
using namespace luce::common;
int main() {
    const char * path="/tmp/ds41-registry-fixture.bin";
    { std::ofstream f(path,std::ios::binary); std::string data(4096,'x'); f<<data; }
    PinnedExpertBudget budget(1<<20);
    std::array<PinnedExpertRange,3> ranges{{{path,0,128},{path,128,128},{path,256,128}}};
    auto base=PinnedExpertStorage::load(budget,ranges);
    AdaptiveExpertRegistry::Version baseline;
    baseline.owner=base;
    for(int j=0;j<3;++j)baseline.projection[j]=base->projection(j);
    hipStream_t stream=nullptr;assert(hipStreamCreate(&stream)==hipSuccess);
    size_t publications=0;
    {
        AdaptiveExpertRegistry registry(budget,[&](const void*const*bases,const void*const*tables,int count,uint64_t epoch,hipStream_t s){
            assert(bases[0]&&bases[1]&&bases[2]&&tables[0]&&tables[1]&&tables[2]);
            assert(count==2&&epoch==publications&&s==stream); ++publications; return true;
        },0);
        registry.bind_layer(0,{base->projection(0),base->projection(1),base->projection(2)},{baseline,baseline});
        assert(registry.request_load(0,1,ranges));
        assert(!registry.request_load(0,1,ranges));
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(registry.stats().ready==0&&std::chrono::steady_clock::now()<deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(registry.stats().ready==1);
        assert(registry.publish_ready(stream,true)==0);
        registry.pause_promotions(true);assert(registry.publish_ready(stream)==0);
        registry.pause_promotions(false);assert(registry.publish_ready(stream)==1);
        registry.record_use(stream);
        hipStream_t other=nullptr;assert(hipStreamCreate(&other)==hipSuccess);
        bool wrong_stream=false;
        try{registry.record_use(other);}catch(const std::invalid_argument&){wrong_stream=true;}
        assert(wrong_stream);assert(hipStreamDestroy(other)==hipSuccess);
        assert(hipStreamSynchronize(stream)==hipSuccess);
        assert(registry.demote(0,1,stream));registry.record_use(stream);
        assert(hipStreamSynchronize(stream)==hipSuccess);registry.collect();
        assert(registry.stats().published==2&&registry.stats().retired==0);
        bool refused=false;std::thread wrong([&]{try{registry.publish_ready(stream);}catch(const std::logic_error&){refused=true;}});wrong.join();assert(refused);
        ranges[0].path="/definitely/missing/ds41";
        assert(registry.request_load(0,0,ranges));
        while(registry.stats().failures==0&&std::chrono::steady_clock::now()<deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(registry.stats().failures==1);
        assert(registry.publish_ready(stream)==0);
        assert(publications==2);
    }
    assert(hipStreamDestroy(stream)==hipSuccess);
    std::remove(path);
    std::cout<<"PASS: worker-only IO, ready baseline retention, bounded admission, owner-only triple publication, epoch order, transaction/pressure guards, event retirement and failure fallback\n";
}
