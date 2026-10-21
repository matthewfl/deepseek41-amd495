#include "deepseek4/engram_read_ahead.h"
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_engram.h"
#include "common/mandatory_workspace_bank.h"
#include <cassert>
#include <cstring>
#include <numeric>
#include <unistd.h>
using namespace luce::common;
struct PhysicalTicket final:ggml_cuda_workspace_reservation {
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    MandatoryWorkspaceBank::Ticket ticket;
    PhysicalTicket(std::shared_ptr<MandatoryWorkspaceBank>b,MandatoryWorkspaceBank::Ticket t):bank(std::move(b)),ticket(std::move(t)){}
    void mark_materialized()noexcept override{ticket.mark_materialized();}
    void retire_after_physical_free()noexcept override{bank->retire_after_physical_free(std::move(ticket),false);}
};
static size_t locked_bytes(){
    FILE*f=std::fopen("/proc/self/status","r");assert(f);char line[256];size_t kb=0;
    while(std::fgets(line,sizeof(line),f))if(std::sscanf(line,"VmLck: %zu kB",&kb)==1)break;
    std::fclose(f);return kb*1024;
}
int main(){
    setenv("LUCE_DS41_ENGRAM_NO_PREFETCH","1",1);
    setenv("LUCE_DS41_ENGRAM_DECODE_READERS","1",1);
    DeepSeek4Weights w;w.n_vocab=129280;
    auto&e=w.engram;e.layer_ids={1,14};e.n_heads=8;e.key_len=256;e.max_ngram=4;e.pad_id=0;
    e.token_map.resize(w.n_vocab);std::iota(e.token_map.begin(),e.token_map.end(),0);
    e.multipliers={3,5,7,9,11,13,15,17};e.primes.assign(48,11);e.offsets.resize(48);
    for(int l=0;l<2;++l)for(int j=0;j<24;++j)e.offsets[l*24+j]=j*11;
    e.rows={264,264};e.tables={{1,0,264,264,0},{14,0,264,264,0}};
    char path[]="/tmp/ds41-engram-ahead-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
    uint8_t raw[264];
    for(int r=0;r<264;++r){for(int j=0;j<256;++j)raw[j]=uint8_t((r+j)%120);std::memset(raw+256,127,8);assert(write(fd,raw,264)==264);}
    close(fd);auto runtime=std::make_shared<DeepSeek4EngramRuntime>();std::string error;
    assert(runtime->init(w,path,&error));w.engram_runtime=runtime;unlink(path);
    const std::vector<int>bands{3,1,2,4};int32_t tokens[10];std::iota(tokens,tokens+10,20);
    const size_t width=w.engram_runtime->key_floats();
    std::vector<float> expected(2*10*width);DeepSeek4EngramTokens history;
    assert(w.engram_runtime->prepare(history,tokens,0,10,expected.data(),&error));
    auto pool=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(pool,2*4*width*4+8192);
    const size_t base_locked=locked_bytes();
    auto reserve=[&](size_t bytes)->std::unique_ptr<ggml_cuda_workspace_reservation>{
        auto t=bank->try_acquire(bytes,MandatoryWorkspaceBank::Domain::Decode);
        return t?std::make_unique<PhysicalTicket>(bank,std::move(t)):nullptr;
    };
    {
        DeepSeek4EngramReadAhead reader;DeepSeek4EngramTokens before;
        reader.start(w,before,tokens,0,bands,false,pool,reserve);
        assert(reader.active()&&reader.layer_scoped());
        for(int l=0;l<2;++l){int first=0;for(size_t b=0;b<bands.size();++b){
            assert(reader.wait(int(b),l));auto owner=reader.pinned_buffer(l,b);assert(owner&&owner->admitted());
            assert(reader.buffer(l,b)==nullptr);assert(owner->size()==size_t(bands[b])*width);
            assert(locked_bytes()>=base_locked+owner->charged_bytes());
            assert(!std::memcmp(owner->data(),expected.data()+(l*10+first)*width,owner->size()*4));
            // Mimic a skipped causal prefix band and a partially consumed tail.
            if(b==2){DeepSeek4EngramKeyView tail{owner->data()+width,width,l};assert(tail.select(l,2,width)==owner->data()+width);}
            owner.reset();reader.release_band(l,b);first+=bands[b];
        }}
        reader.release_consumed();
    }
    assert(bank->snapshot().physical==0&&bank->snapshot().used==0&&!bank->snapshot().poisoned);
    assert(bank->snapshot().peak<=2*4*width*4+8192);
    // Admission failure on a later band must wake the waiter and refund all
    // already materialized slots when the reader is destroyed.
    {
        int calls=0;DeepSeek4EngramReadAhead reader;DeepSeek4EngramTokens before;
        reader.start(w,before,tokens,0,bands,false,pool,[&](size_t n){return ++calls==3?std::unique_ptr<ggml_cuda_workspace_reservation>{}:reserve(n);});
        for(int b=0;b<2;++b){assert(reader.wait(b,0));reader.release_band(0,b);}
        assert(!reader.wait(2,0));
    }
    assert(bank->snapshot().physical==0&&bank->snapshot().used==0&&!bank->snapshot().poisoned);
    // Destruction cancels a producer blocked on its bounded window.
    {
        DeepSeek4EngramReadAhead reader;DeepSeek4EngramTokens before;
        reader.start(w,before,tokens,0,bands,false,pool,reserve);
        assert(reader.wait(0,0));
    }
    assert(bank->snapshot().physical==0&&bank->snapshot().used==0&&!bank->snapshot().poisoned);
    // Actual table-read failure also wakes without publishing a partial owner.
    {
        DeepSeek4EngramReadAhead reader;DeepSeek4EngramTokens missing_history;
        reader.start(w,missing_history,tokens,20,bands,false,pool,reserve);
        assert(!reader.wait(0,0));
    }
    assert(bank->snapshot().physical==0&&bank->snapshot().used==0&&!bank->snapshot().poisoned);
    std::puts("PASS actual tiny-table asynchronous Engram:4bands2layers, bounded pinned payload, skipped/partial consumers, admission/read failure wake and refund");
}
