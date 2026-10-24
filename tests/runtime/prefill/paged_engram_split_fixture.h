#pragma once
// Actual resident catalog and tiny Engram table for the production round oracle.
#include <numeric>
#include <unistd.h>
struct PagedEngramSplitFixture {
    luce::common::DeepSeek4Weights &w;
    std::shared_ptr<luce::common::PinnedOwnerPool> pool=luce::common::PinnedOwnerPool::create();
    std::shared_ptr<luce::common::VmmExpertArena> arena;
    std::unique_ptr<luce::common::PinnedExpertBudget> budget;
    std::shared_ptr<luce::common::VmmBaselineCatalog> catalog;
    ggml_context *ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;int fd=-1;
    std::array<unsigned char,264> row{};
    std::vector<std::pair<ggml_tensor **,ggml_tensor *>> original_hc;
    std::vector<std::pair<ggml_tensor *,std::vector<float>>> hc_values;
    PagedEngramSplitFixture(luce::common::DeepSeek4Weights &weights,std::vector<uint64_t>&pointers):w(weights) {
        using namespace luce::common;
        auto &l=w.layers[0];std::array<ggml_tensor*,3> tensors{l.ffn_gate_exps,l.ffn_up_exps,l.ffn_down_exps};
        std::array<size_t,3> bytes{};for(int j=0;j<3;++j)bytes[j]=ggml_nbytes(tensors[j])/6;
        arena=std::make_shared<VmmExpertArena>(0,6,2,bytes,true,pool);
        budget=std::make_unique<PinnedExpertBudget>(arena->group_bytes()*arena->group_count());
        catalog=VmmBaselineCatalog::create_pinned(pool,[](int,size_t)->std::shared_ptr<VmmExpertArena::Group>{throw std::runtime_error("unexpected fixture restore");});
        for(size_t group=0;group<arena->group_count();++group){
            auto owner=arena->load(*budget,group,[&](size_t slot,void *dest,size_t n){
                assert(hipMemcpy(dest,static_cast<char*>(tensors[slot]->data)+group*2*bytes[slot],n,hipMemcpyDeviceToDevice)==hipSuccess);
            });
            catalog->adopt(0,group,owner);catalog->adopt(1,group,std::move(owner));
        }
        catalog->start();
        for(int j=0;j<3;++j)for(int expert=0;expert<6;++expert)
            pointers[size_t(j)*6+expert]=reinterpret_cast<uintptr_t>(arena->projection_base(j))+size_t(expert)*bytes[j];
        ggml_backend_tensor_set(l.adaptive_expert_pointers,pointers.data(),0,pointers.size()*8);
        // Production hasher geometry: two tables, 24 rows per token.
        // Layer14 is intentionally outside this two-layer random target; its
        // I/O still completes before any caller history can be published.
        auto&e=w.engram;e.layer_ids={1,14};e.n_heads=8;e.key_len=256;e.max_ngram=4;e.pad_id=0;
        e.token_map.resize(w.n_vocab);std::iota(e.token_map.begin(),e.token_map.end(),0);
        e.multipliers={3,5,7,9,11,13,15,17};e.primes.assign(48,11);e.offsets.resize(48);
        for(int layer=0;layer<2;++layer)for(int j=0;j<24;++j)e.offsets[layer*24+j]=j*11;
        e.rows={264,264};e.tables={{1,0,264,264,0},{14,0,264,264,0}};
        char path[]="/tmp/ds41-prefix-round-XXXXXX";fd=mkstemp(path);assert(fd>=0);
        for(size_t i=0;i<256;++i)row[i]=uint8_t(i%100);std::fill(row.begin()+256,row.end(),127);restore_file();
        auto runtime=std::make_shared<DeepSeek4EngramRuntime>();std::string error;assert(runtime->init(w,path,&error));w.engram_runtime=runtime;unlink(path);
        ctx=ggml_init({32*ggml_tensor_overhead(),nullptr,true});assert(ctx);
        // Synthetic random-target HC functions use F16, outside the qualified
        // production dense branch. Expand their EXACT values to admitted F32;
        // both the full/q1 oracle and split use these same weights.
        const auto expand_hc=[&](ggml_tensor **slot){
            auto *old=*slot;assert(old&&old->type==GGML_TYPE_F16);
            std::vector<ggml_fp16_t> half(ggml_nelements(old));
            ggml_backend_tensor_get(old,half.data(),0,half.size()*2);
            std::vector<float> values(half.size());
            for(size_t i=0;i<half.size();++i)values[i]=ggml_fp16_to_fp32(half[i]);
            auto *expanded=ggml_new_tensor(ctx,GGML_TYPE_F32,GGML_MAX_DIMS,old->ne);
            original_hc.emplace_back(slot,old);*slot=expanded;
            hc_values.emplace_back(expanded,std::move(values));
        };
        for(auto &layer:w.layers){expand_hc(&layer.hc_attn_fn);expand_hc(&layer.hc_ffn_fn);}
        expand_hc(&w.output_hc_fn);
        auto &layer=w.layers[1];layer.engram_wkv=ggml_new_tensor_2d(ctx,GGML_TYPE_MXFP8,24*256,w.n_embd*(w.n_hc+1));
        layer.engram_q=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,w.n_embd,w.n_hc);
        layer.engram_k=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,w.n_embd,w.n_hc);
        buffer=ggml_backend_alloc_ctx_tensors(ctx,w.backend);assert(buffer);ggml_backend_buffer_clear(buffer,0);
        for(auto &entry:hc_values)ggml_backend_tensor_set(entry.first,entry.second.data(),0,entry.second.size()*4);
        // Nonzero native projection, deterministic encoded payload.
        std::vector<float> values(ggml_nelements(layer.engram_wkv),.001f);
        std::vector<char> encoded(ggml_nbytes(layer.engram_wkv));
        assert(ggml_quantize_chunk(GGML_TYPE_MXFP8,values.data(),encoded.data(),0,layer.engram_wkv->ne[1],24*256,nullptr)==encoded.size());
        ggml_backend_tensor_set(layer.engram_wkv,encoded.data(),0,encoded.size());
    }
    void restore_file(){assert(ftruncate(fd,264*264)==0);for(int i=0;i<264;++i)assert(pwrite(fd,row.data(),row.size(),i*264)==264);}
    void bind(ds41_fixture::AdaptiveFixture &adaptive){
        adaptive.registry->bind_baseline_catalog(catalog,2);adaptive.registry->require_baseline_ready();
        // The monitor-disabled synthetic registry defaults to unavailable.
        // Explicit healthy admission, with ZERO optional headroom/growth.
        luce::common::LinuxPressureDecision quiet;
        quiet.pause_promotions=false;quiet.severe=false;quiet.optional_headroom=0;
        quiet.reason=luce::common::PressureReason::quiet;
        adaptive.registry->notify_pressure(quiet);
        auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(adaptive.provider,size_t(256)<<20);
        assert(ggml_backend_cuda_set_eager_pool_budget(w.backend,budget));
    }
    ~PagedEngramSplitFixture(){
        luce::common::deepseek4_release_runtime_graphs(w);w.engram_runtime.reset();w.engram={};
        w.layers[1].engram_wkv=w.layers[1].engram_q=w.layers[1].engram_k=nullptr;
        for(auto &entry:original_hc)*entry.first=entry.second;
        ggml_backend_buffer_free(buffer);ggml_free(ctx);if(fd>=0)close(fd);
    }
};
