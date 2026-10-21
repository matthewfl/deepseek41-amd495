#include "deepseek4/dspark_host_scratch.h"
#include "deepseek4/deepseek4_spec_sampling.h"
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>

static thread_local bool forbid_allocations = false;
void *operator new(std::size_t bytes) {
    if (forbid_allocations) throw std::bad_alloc();
    if (auto *result = std::malloc(bytes ? bytes : 1)) return result;
    throw std::bad_alloc();
}
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { std::free(pointer); }
using namespace luce::common;
int main() {
    constexpr int vocabulary=8193;
    DSparkHostScratchGeometry geometry{16,5,3,vocabulary,64,true};
    auto owner=std::make_shared<std::vector<std::max_align_t>>(
        (geometry.bytes()+sizeof(std::max_align_t)-1)/sizeof(std::max_align_t));
    auto scratch=geometry.bind(owner->data(),owner->size()*sizeof(std::max_align_t),owner);
    SamplerDistributionWorkspace workspace;
    auto &row=scratch.sampling[0];
    workspace.logits.bind(row.logits);workspace.probabilities.bind(row.probabilities);
    workspace.masses.bind(row.masses);workspace.candidates.bind(row.candidates);
    workspace.counts.bind(row.counts);
    BoundedHostBuffer<std::pair<float,int>> output;
    output.bind(row.distribution);
    std::vector<float> logits(vocabulary);
    for (int i=0;i<vocabulary;++i) logits[size_t(i)]=float((i*17)%83-41)*.03125f;
    std::vector<int32_t> history{4,4,4,7,12,17,256,-3,999};
    for (float temperature : {0.f,.75f}) for (int top_k : {0,31})
    for (float top_p : {1.f,.73f}) for (int penalties=0;penalties<8;++penalties) {
        SamplerCfg cfg;cfg.temp=temperature;cfg.top_k=top_k;cfg.top_p=top_p;
        cfg.rep_window=7;
        if (penalties&1) cfg.rep_pen=1.17f;
        if (penalties&2) cfg.freq_pen=.13f;
        if (penalties&4) cfg.pres_pen=.21f;
        std::vector<std::pair<float,int>> reference;
        sampler_distribution(logits.data(),vocabulary,cfg,history,reference);
        forbid_allocations=true;
        sampler_distribution_bounded(logits.data(),vocabulary,cfg,
            {history.data(),history.size()},output,workspace);
        forbid_allocations=false;
        assert(output.size()==reference.size());
        for (size_t i=0;i<reference.size();++i) assert(output[i]==reference[i]);
        for (double uniform : {0.,.1,.5,.999999})
            assert(sampler_draw(output.view(),uniform)==sampler_draw(reference,uniform));
    }
    bool missing_failed=false;
    try {
        SamplerDistributionWorkspace missing;
        sampler_distribution_bounded(logits.data(),vocabulary,SamplerCfg{}, {},output,missing);
    } catch (const std::invalid_argument &) { missing_failed=true; }
    assert(missing_failed);
    BoundedHostBuffer<std::pair<float,int>> too_small;
    std::pair<float,int> sentinel{.25f,9};
    too_small.bind({&sentinel,1});
    bool capacity_failed=false;
    try {
        sampler_distribution_bounded(logits.data(),vocabulary,SamplerCfg{}, {},too_small,workspace);
    } catch (const std::length_error &) { capacity_failed=true; }
    assert(capacity_failed&&sentinel.first==.25f&&sentinel.second==9);
    DSparkSpecSampling request;
    request.history={1,2,3};request.bind_history(scratch.history);
    assert(request.history.empty()&&request.history_view().size()==3);
    for (size_t i=3;i<scratch.history.size();++i) request.append_history(int32_t(i));
    bool failed=false;
    try {request.append_history(9);} catch(const std::length_error &) {failed=true;}
    assert(failed&&request.history_view().size()==65);
}
