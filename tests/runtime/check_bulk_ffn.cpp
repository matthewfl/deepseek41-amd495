#include "ggml.h"
#include "ggml-ds41-bulk.h"
#include <cassert>
#include <cstring>
#include <initializer_list>

int main() {
    for (int tokens : {6, 64, 512, 8192}) {
        const auto layout = ggml_ds41_bulk_layout(5120, 2304, 6, tokens, 384);
        assert(layout.bytes > 0 && layout.bytes % 16 == 0);
        const size_t offsets[] = {layout.compact_input, layout.native_input, layout.hidden, layout.native_hidden, layout.routed,
            layout.ids_src, layout.ids_dst, layout.bounds, layout.desc_big, layout.desc_small};
        for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
            assert(offsets[i] % 16 == 0 && offsets[i] < layout.bytes);
            if (i) assert(offsets[i] > offsets[i - 1]);
        }
    }
    assert(ggml_ds41_bulk_layout(5120, 2304, 6, 5, 384).bytes == 0);
    assert(ggml_ds41_bulk_layout(5120, 2304, 6, 65536, 384).bytes == 0);
    ggml_init_params parameters{};
    parameters.mem_size = ggml_tensor_overhead() * 32 + 4096;
    parameters.no_alloc = true;
    auto *ctx = ggml_init(parameters);
    assert(ctx);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);
    auto *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, 64);
    auto *routing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6, 64);
    auto *pointers = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 8, 6);
    auto *formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 8);
    auto *shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);
    auto *output = ggml_ds41_bulk_ffn(ctx, input, ids, routing, pointers, formats, shared, 256, 10.f);
    assert(output->op == GGML_OP_DS41_BULK_FFN && ggml_are_same_shape(input, output));
    assert(output->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]==GGML_DS41_BULK_ALLOW_IQ1);
    static_assert((GGML_DS41_BULK_ALLOW_IQ1|GGML_DS41_BULK_COMPACT_ONLY)==3);
    assert(output->src[3] == pointers && output->src[4] == formats);
    const auto layout = ggml_ds41_bulk_layout(256, 256, 6, 64, 8);
    assert(ggml_nbytes(output->src[5]) == layout.bytes);
    assert(std::strcmp(ggml_op_name(output->op), "DS41_BULK_FFN") == 0);
    assert(layout.selected_ids==0);
    auto *banks=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,24,6);
    auto *codecs=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,24);
    const auto profiled=ggml_ds41_bulk_profile_layout(256,256,6,64,8);
    const auto physical=ggml_ds41_bulk_layout(256,256,6,64,24);
    assert(profiled.selected_ids==physical.bytes && profiled.bytes==physical.bytes+6*64*4);
    for(int profile=0;profile<3;++profile) {
        auto *op=ggml_ds41_bulk_profiled_ffn(ctx,input,ids,routing,banks,codecs,shared,256,10.f,8,profile);
        assert(ggml_nbytes(op->src[5])==profiled.bytes && op->src[1]==ids);
        assert(op->op_params[GGML_DS41_BULK_PROFILE_EXPERTS_PARAM]==8);
        assert(op->op_params[GGML_DS41_BULK_PROFILE_PARAM]==profile);
        assert(op->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]==GGML_DS41_BULK_ALLOW_IQ1);
    }
    assert(!ggml_ds41_bulk_profile_layout(256,256,6,64,0).bytes);
    assert(!ggml_ds41_bulk_profile_layout(256,256,6,64,2147483647).bytes);
    static_assert(GGML_MAX_OP_PARAMS>=15*sizeof(int32_t));
    ggml_ds41_bulk_profile_plan plan{};plan.profile=-1;plan.count=4;
    const int profiles[4]={0,1,2,1};
    for(int i=0;i<4;++i){plan.ends[i]=16*(i+1);plan.profiles[i]=profiles[i];}
    assert(ggml_ds41_bulk_plan_policy(plan,64)==GGML_DS41_BULK_ALLOW_IQ1);
    auto *mixed=ggml_ds41_bulk_segmented_ffn(ctx,input,ids,routing,banks,codecs,shared,256,10.f,8,&plan);
    assert(ggml_nbytes(mixed->src[5])==profiled.bytes);
    const auto copied=ggml_ds41_bulk_read_plan(mixed->op_params);
    assert(copied.count==4&&copied.profile==-1);
    for(int i=0;i<4;++i)assert(copied.ends[i]==plan.ends[i]&&copied.profiles[i]==plan.profiles[i]);
    plan.profiles[0]=1;
    assert(ggml_ds41_bulk_plan_policy(plan,64)==GGML_DS41_BULK_ALLOW_IQ1);
    assert(ggml_ds41_bulk_read_plan(mixed->op_params).profiles[0]==0);
    auto bad=plan;bad.count=5;assert(ggml_ds41_bulk_plan_policy(bad,64)==-1);
    bad=plan;bad.ends[1]=bad.ends[0];assert(ggml_ds41_bulk_plan_policy(bad,64)==-1);
    bad=plan;bad.ends[3]=63;assert(ggml_ds41_bulk_plan_policy(bad,64)==-1);
    bad=plan;bad.profiles[2]=3;assert(ggml_ds41_bulk_plan_policy(bad,64)==-1);
    ggml_free(ctx);
}
