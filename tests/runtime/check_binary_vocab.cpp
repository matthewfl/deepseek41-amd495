// Typed IDs and visible scratch storage prevent sparse-logit misuse and hidden
// inference allocation outside the graph's startup capacity estimate.
#include "ggml.h"
#include "ggml-ds41-vocab.h"
#include <cassert>
#include <cstring>
int main() {
    auto *ctx=ggml_init({ggml_tensor_overhead()*64+4096,nullptr,true});
    auto *weights=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,5120,129280);
    auto *packed=ggml_ds41_vocab_pack(ctx,weights);
    assert(ggml_nbytes(packed)==83256320);
    for(int lanes=1;lanes<=5;lanes++) {
        auto *queries=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,lanes);
        auto *ids=ggml_ds41_vocab_top1(ctx,weights,packed,queries,1024);
        assert(ids->type==GGML_TYPE_I32 && ggml_nelements(ids)==lanes);
        assert(ids->view_src && ids->view_src->op==GGML_OP_DS41_VOCAB_TOP1);
        assert(ggml_nbytes(ids->view_src)>ggml_nbytes(ids)+129280*sizeof(float));
        const int scan_lanes=lanes==2||lanes==3?lanes:1;
        assert(ggml_nelements(ids->view_src)==lanes+scan_lanes*(1280+2+129280)+2*1024+260);
        assert(ids->view_src->src[0]==weights && ids->view_src->src[2]==queries);
        assert(std::strcmp(ggml_op_name(ids->view_src->op),"DS41_VOCAB_TOP1")==0);
        auto *bias=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,129280,lanes);
        auto *biased=ggml_ds41_vocab_top1_bias(ctx,weights,packed,queries,bias,4096);
        assert(biased->view_src->src[3]==bias && biased->type==GGML_TYPE_I32);
        assert(ggml_nelements(biased)==lanes);
        assert(ggml_nbytes(biased->view_src)>ggml_nbytes(ids->view_src));
        assert(ids->view_src->src[3]==nullptr);
    }
    ggml_free(ctx);
}
