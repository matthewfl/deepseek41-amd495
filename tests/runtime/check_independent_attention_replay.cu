// Actual typed q4 graph + admitted scratch + capture/replay, no model weights.
#include "common.cuh"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/cuda_graph_overrides.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-backend-impl.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
using namespace luce::common;
struct IndependentAttentionOwner {
    ggml_backend_t backend;
    ggml_context *ctx=ggml_init({2u<<20,nullptr,true});
    ggml_backend_buffer_t buffer=nullptr;
    ggml_tensor *query,*raw,*keys,*maps,*selected,*mask,*sinks,*batched;
    ggml_cgraph *serial,*batch;
    std::vector<ggml_tensor*> oracle;
    explicit IndependentAttentionOwner(ggml_backend_t b):backend(b){
        constexpr int d=512,q=4,h=64,n=768;
        query=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,q,h);
        raw=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,128,q);
        keys=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,d,q*n);
        maps=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,n,q);
        selected=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,512,q);
        mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,128+n,q);
        sinks=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,h);
        auto make=[&](ggml_tensor *qr,ggml_tensor *kv,ggml_tensor *map,ggml_tensor *selection,ggml_tensor *visible){
            auto *out=ggml_flash_attn_ext(ctx,qr,kv,kv,visible,1.f/std::sqrt(512.f),0,0);
            ggml_flash_attn_ext_set_ds4_sparse(out,128,128,-512,32);
            ggml_flash_attn_ext_set_ds4_indexer_topk(out,selection);
            ggml_flash_attn_ext_set_ds4_paged_kv(out,keys,map);ggml_flash_attn_ext_add_sinks(out,sinks);
            ggml_set_output(out);return out;
        };
        serial=ggml_new_graph(ctx);
        for(int lane=0;lane<q;++lane){
            auto *qr=ggml_view_3d(ctx,query,d,1,h,query->nb[1],query->nb[2],lane*query->nb[1]);
            auto *kv=ggml_view_3d(ctx,raw,d,128,1,raw->nb[1],raw->nb[2],lane*raw->nb[2]);
            auto *map=ggml_view_1d(ctx,maps,n,lane*maps->nb[1]);
            auto *sel=ggml_view_2d(ctx,selected,512,1,selected->nb[1],lane*selected->nb[1]);
            auto *visible=ggml_view_2d(ctx,mask,128+n,1,mask->nb[1],lane*mask->nb[1]);
            oracle.push_back(make(qr,kv,map,sel,visible));ggml_build_forward_expand(serial,oracle.back());
        }
        batch=ggml_new_graph(ctx);batched=make(query,raw,maps,selected,mask);ggml_build_forward_expand(batch,batched);
        buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
        std::vector<float> rv(d*128*q),sv(h);std::vector<ggml_fp16_t> kv(size_t(d)*q*n);
        for(size_t i=0;i<rv.size();++i)rv[i]=float(int(i%113)-56)*.003f;
        for(size_t i=0;i<kv.size();++i)kv[i]=ggml_fp32_to_fp16(float(int((i*17+13)%137)-68)*.002f);
        ggml_backend_tensor_set(raw,rv.data(),0,rv.size()*4);ggml_backend_tensor_set(keys,kv.data(),0,kv.size()*2);
        ggml_backend_tensor_set(sinks,sv.data(),0,sv.size()*4);
    }
    void upload(int round){
        std::vector<float> q(512*4*64);std::vector<int32_t> map(768*4),sel(512*4);
        std::vector<ggml_fp16_t> visible((128+768)*4,ggml_fp32_to_fp16(-INFINITY));
        for(size_t i=0;i<q.size();++i)q[i]=float(int((i*23+round*19)%157)-78)*.004f;
        for(int lane=0;lane<4;++lane){
            for(int r=0;r<768;++r)map[lane*768+r]=lane*768+((r/64+round+lane)%12)*64+r%64;
            for(int r=0;r<512;++r)sel[lane*512+r]=(r*251+lane*13+round*7)%768;
            for(int r=0;r<128+700-lane*31-round;++r)visible[lane*(128+768)+r]=ggml_fp32_to_fp16(0.f);
        }
        ggml_backend_tensor_set(query,q.data(),0,q.size()*4);ggml_backend_tensor_set(maps,map.data(),0,map.size()*4);
        ggml_backend_tensor_set(selected,sel.data(),0,sel.size()*4);ggml_backend_tensor_set(mask,visible.data(),0,visible.size()*2);
    }
    ~IndependentAttentionOwner(){
        ggml_backend_synchronize(backend);
        ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
    }
};
int main(){
    setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
    setenv("GGML_CUDA_MLA_STREAM_TOPK","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA","1",1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS","5",1);setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS","1",1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES","16",1);
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,512u<<20);
    auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata,bank,128u<<20,metadata,256u<<20);
    assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
    auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,8u<<20);
    assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
    auto owner=std::make_shared<IndependentAttentionOwner>(backend);
    assert(ggml_backend_supports_op(backend,owner->batched));
    setenv("GGML_CUDA_MLA_STREAM_WMMA","0",1);
    assert(!ggml_backend_supports_op(backend,owner->batched));
    setenv("GGML_CUDA_MLA_STREAM_WMMA","1",1);
    owner->maps->ne[1]=3;assert(!ggml_backend_supports_op(backend,owner->batched));owner->maps->ne[1]=4;
    // A contiguous F16 raw tensor must not enter the float-addressed paged kernel.
    auto *half_raw=ggml_new_tensor_3d(owner->ctx,GGML_TYPE_F16,512,128,4);
    owner->batched->src[1]=half_raw;owner->batched->src[2]=half_raw;
    assert(!ggml_backend_supports_op(backend,owner->batched));
    owner->batched->src[1]=owner->raw;owner->batched->src[2]=owner->raw;
    auto proof=std::static_pointer_cast<const void>(owner); // Retains every actual input/output/context owner.
    std::vector<std::vector<float>> reference;
    {ScopedCudaGraphOverrides eager(true);
        setenv("GGML_CUDA_EAGER_REPLAY","0",1);
        for(int round=0;round<6;++round){
            owner->upload(round);assert(ggml_backend_graph_compute(backend,owner->serial)==GGML_STATUS_SUCCESS);
            std::vector<float> values(4*64*512);
            for(int lane=0;lane<4;++lane)ggml_backend_tensor_get(owner->oracle[lane],values.data()+lane*64*512,0,64*512*4);
            reference.push_back(std::move(values));
        }
    }
    ggml_cuda_eager_replay_stats before{},after{};
    assert(ggml_backend_cuda_eager_replay_get_stats(backend,&before));
    {ScopedCudaGraphOverrides eager(true);
        for(int round=0;round<6;++round){
            owner->upload(round);std::vector<float> actual(reference[round].size());
            setenv("GGML_CUDA_EAGER_REPLAY","1",1);
            assert(ggml_backend_cuda_eager_replay_begin(backend,owner->batch,proof));
            assert(ggml_backend_graph_compute(backend,owner->batch)==GGML_STATUS_SUCCESS);
            ggml_backend_cuda_eager_replay_end(backend);
            ggml_backend_tensor_get(owner->batched,actual.data(),0,actual.size()*4);
            assert(actual==reference[round]);for(float x:actual)assert(std::isfinite(x));
        }
    }
    assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));
    std::printf("independent-attention captures=%llu replays=%llu fallbacks=%llu exact=1 dynamic_query_map_mask_topk=1\n",
        (unsigned long long)(after.captures-before.captures),(unsigned long long)(after.replays-before.replays),
        (unsigned long long)(after.fallbacks-before.fallbacks));
    assert(after.captures>before.captures&&after.replays>=before.replays+4&&after.fallbacks==before.fallbacks);
    proof.reset();owner.reset();ggml_backend_free(backend);
}
