// Typed IDs and visible scratch storage prevent sparse-logit misuse and hidden
// inference allocation outside the graph's startup capacity estimate.
#include "ggml.h"
#include <cassert>
#include <cstring>
int main() {
    auto *ctx=ggml_init({ggml_tensor_overhead()*32+4096,nullptr,true});
    auto *weights=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,5120,129280);
    auto *packed=ggml_ds41_vocab_pack(ctx,weights);
    assert(ggml_nbytes(packed)==83256320);
    for(int lanes=1;lanes<=5;lanes++) {
        auto *queries=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,lanes);
        auto *ids=ggml_ds41_vocab_top1(ctx,weights,packed,queries,1024);
        assert(ids->type==GGML_TYPE_I32 && ggml_nelements(ids)==lanes);
        assert(ids->view_src && ids->view_src->op==GGML_OP_DS41_VOCAB_TOP1);
        assert(ggml_nbytes(ids->view_src)>ggml_nbytes(ids)+129280*sizeof(float));
        assert(ids->view_src->src[0]==weights && ids->view_src->src[2]==queries);
        assert(std::strcmp(ggml_op_name(ids->view_src->op),"DS41_VOCAB_TOP1")==0);
    }
    ggml_free(ctx);
}
