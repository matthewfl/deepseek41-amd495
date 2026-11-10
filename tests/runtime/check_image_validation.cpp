#include "deepseek4/deepseek4_internal.h"
#include "common/moe_hybrid_storage.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
struct Fixture {
    ggml_context *ctx=ggml_init({1024*ggml_tensor_overhead(),nullptr,true});
    DeepSeek4Weights w;
    DeepSeek4Cache cache;
    ggml_tensor *scalar=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
    std::vector<int32_t> tokens;
    luce::vision::TokenSpan span{12,12,20,20};
    Fixture(bool v41=true) {
        w.n_layer=v41?40:4;w.n_vocab=129280;w.n_expert=384;
        w.layers.resize(w.n_layer);cache.layers.resize(w.n_layer);
        cache.max_ctx=4096;cache.prefill_mode=PrefillAttentionMode::Sparse;
        w.compress_ratios.resize(w.n_layer);
        if(v41) {
            w.shared_comp_cache=w.shared_index_topk=true;
            w.kv_source_flags.resize(40);w.index_source_flags.resize(40);
            w.kv_src.resize(40);w.idx_src.resize(40);
            const int kvs[]={2,8,14,20},idxs[]={2,8,14,20,24,28,32,36};
            int kv=-1,idx=-1;
            for(int i=0;i<40;++i) {
                for(int s:kvs)if(i==s){kv=i;w.kv_source_flags[i]=1;}
                for(int s:idxs)if(i==s){idx=i;w.index_source_flags[i]=1;}
                w.kv_src[i]=kv;w.idx_src[i]=idx;
                w.compress_ratios[i]=i<2?0:i<20?2:1;
            }
        } else w.compress_ratios={0,0,4,128};
        for(int i=0;i<w.n_layer;++i) {
            auto &l=w.layers[i];auto &c=cache.layers[i];
            l.ffn_gate_bias_vl=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,384);
            c.raw_kv=scalar;
            if(deepseek4_is_kv_source(w,i)) {
                l.attn_compressor_kv=l.attn_compressor_norm=scalar;c.comp_kv=scalar;
                if(w.compress_ratios[i]>1) {
                    l.attn_compressor_gate=scalar;
                    c.attn_compressor.state_kv=c.attn_compressor.state_score=scalar;
                }
            }
            if(deepseek4_is_index_source(w,i)) {
                l.indexer_attn_q_b=l.indexer_proj=scalar;
                if(v41 && deepseek4_is_kv_source(w,i)) {
                    l.indexer_k=l.indexer_k_norm=scalar;c.index_comp_kv=scalar;
                } else if(!v41) {
                    l.indexer_compressor_kv=l.indexer_compressor_gate=l.indexer_compressor_norm=scalar;
                    c.indexer_compressor.state_kv=c.indexer_compressor.state_score=c.index_comp_kv=scalar;
                }
            }
        }
        tokens.assign(16,42);
        for(int t=2;t<10;++t) tokens[t]=w.n_vocab+(t%4);
    }
    ~Fixture(){ggml_free(ctx);}
    bool valid(int count=16,int position=10,luce::vision::ImageSpanView spans={}) {
        if(!spans.data)spans={&span,1};
        bool has=false;std::string error;
        bool ok=deepseek4_validate_image_batch(w,cache,nullptr,tokens.data(),count,position,spans,has,error);
        if(ok)assert(has);
        else assert(!error.empty());
        return ok;
    }
};
int main() {
    {
        Fixture f;
        assert(f.valid()); // Exact 40-layer 2/1 source topology; reader state absent.
        assert(!f.w.layers[20].attn_compressor_gate && !f.cache.layers[20].attn_compressor.state_kv);
        assert(!f.w.layers[24].indexer_k && !f.cache.layers[24].comp_kv);
        DeepSeek4LayerMajorBand band;band.tentative_layer_journal=f.scalar;
        f.cache.prefill_mode=PrefillAttentionMode::Dense;f.cache.layer_major_band=&band;
        assert(f.valid());
        band.tentative_layer_journal=nullptr;assert(!f.valid());
    }
    {Fixture f(false);assert(f.valid());} // Legacy ratio-4/128 ownership remains valid.
    {Fixture f;f.cache.layers[8].comp_kv=nullptr;assert(!f.valid());}
    {Fixture f;f.cache.layers[2].attn_compressor.state_score=nullptr;assert(!f.valid());}
    {Fixture f;f.w.layers[8].attn_compressor_gate=nullptr;assert(!f.valid());}
    {Fixture f;f.w.layers[20].attn_compressor_norm=nullptr;assert(!f.valid());}
    {Fixture f;f.cache.layers[20].index_comp_kv=nullptr;assert(!f.valid());}
    {Fixture f;f.w.layers[2].indexer_k_norm=nullptr;assert(!f.valid());}
    {Fixture f;f.w.layers[24].indexer_attn_q_b=nullptr;assert(!f.valid());}
    {Fixture f;f.w.layers[36].indexer_proj=nullptr;assert(!f.valid());}
    {Fixture f;f.w.kv_src[9]=99;assert(!f.valid());}
    {Fixture f;f.w.idx_src[24]=28;assert(!f.valid());}
    {Fixture f;f.w.kv_source_flags.resize(3);assert(!f.valid());}
    {Fixture f;f.w.layers[1].ffn_gate_bias_vl=f.scalar;assert(!f.valid());}
    {Fixture f;f.cache.layers[39].raw_kv=nullptr;assert(!f.valid());}
    {Fixture f;f.tokens[2]=42;assert(!f.valid());}
    {Fixture f;assert(!f.valid(5));} // Splits image block.
    {Fixture f(false);f.cache.layers[2].indexer_compressor.state_score=nullptr;assert(!f.valid());}
    {Fixture f;f.w.moe_hybrid=true;assert(!f.valid());}
    std::cout<<"PASS actual image validator: V4.1 40-layer shared 2/1 caches, legacy 4/128, dense/sparse and negative contracts\n";
}
