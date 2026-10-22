#include "ggml.h"
#include "ggml-ds41-indexer.h"
#include "deepseek4/deepseek4_indexer_policy.h"
#include <cassert>
#include <cstring>
using luce::common::deepseek4_binary_indexer_eligible;
int main() {
    assert(deepseek4_binary_indexer_eligible(65536,1,2048,512,false));
    assert(deepseek4_binary_indexer_eligible(32768,5,4096,512,false));
    assert(!deepseek4_binary_indexer_eligible(65536,6,2048,512,false));
    assert(!deepseek4_binary_indexer_eligible(65536,4096,2048,512,false));
    assert(!deepseek4_binary_indexer_eligible(65536,1,2048,512,true));
    assert(!deepseek4_binary_indexer_eligible(65536,1,0,512,false));
    assert(!deepseek4_binary_indexer_eligible(1024,1,2048,512,false));
    auto *ctx=ggml_init({ggml_tensor_overhead()*64+4096,nullptr,true});
    auto *keys=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,128,65536);
    auto *packed=ggml_ds41_indexer_pack(ctx,keys);
    assert(ggml_nbytes(packed)==65536*20);
    for(int tokens=1;tokens<=5;tokens++) {
        auto *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,32,tokens);
        auto *hw=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,tokens);
        auto *map=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,32768);
        auto *mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32768,tokens);
        auto *blocks=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,2048,tokens);
        auto *ids=ggml_ds41_indexer_topk(ctx,q,hw,keys,packed,mask,map,blocks,
            65536,1,2048,512,true,8);
        assert(ids->type==GGML_TYPE_I32 && ids->ne[0]==512 && ids->ne[1]==tokens);
        auto *backing=ids->view_src;
        assert(backing && backing->op==GGML_OP_DS41_INDEXER_TOPK);
        assert(backing->src[2]==keys && backing->src[5]==map && backing->src[6]==blocks);
        auto layout=ggml_ds41_indexer_layout_make(32768,32,tokens,2048,512);
        assert(ggml_nbytes(backing)==layout.bytes && layout.bytes%256==0);
        assert(layout.approximate>=size_t(tokens)*512*4 && layout.temporary+layout.temporary_bytes<=layout.bytes);
        assert(std::strcmp(ggml_op_name(backing->op),"DS41_INDEXER_TOPK")==0);
    }
    ggml_free(ctx);
}
