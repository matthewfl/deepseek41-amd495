#ifdef NDEBUG
#error assertions required
#endif
// Actual fused shortlist/confidence graph, independent CPU classifier and
// deliberately divergent proposal chain. No model backend or target changes.
#include "common/dspark_head.h"
#include "common/dspark_head_sizing.h"
#include "common/ddtree.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cuda-trace.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace luce::common;
static std::atomic<size_t> shortlist_dispatches{0};
static int trace_push(const char *label){if(std::strstr(label,"op=DS41_VOCAB_TOP1 "))++shortlist_dispatches;return 0;}
static int trace_pop(){return 0;}
static double now(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char **argv){
    assert(argc==1||(argc==2&&std::strcmp(argv[1],"--full-vocab")==0));
    assert(ggml_backend_cuda_trace_install_callbacks({trace_push,trace_pop}));
    auto *backend=ggml_backend_cuda_init(0);assert(backend);
    constexpr int D=5120,R=256;const int V=argc==2?129280:4096;
    auto *ctx=ggml_init({size_t(2)<<20,nullptr,true});assert(ctx);
    DraftWeights dw{};dw.n_embd=D;dw.dspark.enabled=true;dw.dspark.markov_rank=R;dw.dspark.vocab_size=V;dw.dspark.confidence_dim=D+R;
    auto *head=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,D,V);
    dw.dspark.markov_w1=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,R,V);
    dw.dspark.markov_w2=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,R,V);
    dw.dspark.confidence_w=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,D+R,1);
    dw.dspark.confidence_b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
    auto *packed=ggml_ds41_vocab_pack(ctx,head);auto pack_op=packed->op;
    auto *pack_graph=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(pack_graph,packed);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::vector<ggml_bf16_t> weights(size_t(D)*V),w1(size_t(R)*V),w2(w1.size()),cw(D+R);
    auto bf=[](float x){return ggml_fp32_to_bf16(x);};auto fp=[](ggml_bf16_t x){return ggml_bf16_to_fp32(x);};
    cw[0]=bf(.125f);cw[1]=bf(-.25f);cw[2]=bf(.5f);cw[3]=bf(.0625f);cw[D]=bf(.75f);cw[D+1]=bf(-.5f);
    float bias=.125f;ggml_backend_tensor_set(dw.dspark.confidence_w,cw.data(),0,cw.size()*2);ggml_backend_tensor_set(dw.dspark.confidence_b,&bias,0,4);
    std::vector<float> hidden(6*D),captured_raw(5*D),raw(6*D);
    for(int row=0;row<5;++row){captured_raw[row*D]=.5f*(row+1);captured_raw[row*D+1]=-.75f;captured_raw[row*D+2]=.25f;captured_raw[row*D+3]=1.f;}
    // Capture files contain UNPADDED block rows. Production prepends one
    // dummy before the public head API, whose stage skips that dummy again.
    std::copy(captured_raw.begin(),captured_raw.end(),raw.begin()+D);
    auto upload=[&]{
        dspark_release_thread_runtime_cache();
        ggml_backend_tensor_set(head,weights.data(),0,weights.size()*2);
        ggml_backend_tensor_set(dw.dspark.markov_w1,w1.data(),0,w1.size()*2);ggml_backend_tensor_set(dw.dspark.markov_w2,w2.data(),0,w2.size()*2);
        packed->op=pack_op;packed->src[0]=head;assert(ggml_backend_graph_compute(backend,pack_graph)==GGML_STATUS_SUCCESS);packed->op=GGML_OP_NONE;packed->src[0]=nullptr;
    };
    auto run=[&](int q,int k,bool confidence,std::vector<int32_t>&ids,std::vector<float>&prob){
        const auto before=shortlist_dispatches.load();
        assert(dspark_markov_correct_greedy_chain_fused(dw,backend,head,hidden.data(),q,3,ids,
            confidence?&prob:nullptr,confidence?raw.data():nullptr,nullptr,k?packed:nullptr,k));
        assert(shortlist_dispatches.load()-before==size_t(k?q-1:0));
        if(confidence){assert(prob.size()==size_t(q-1));for(int j=0;j<q-1;++j){
            double z=bias;for(int col=0;col<D;++col)z+=double(fp(cw[col]))*captured_raw[j*D+col];
            for(int col=0;col<R;++col)z+=double(fp(cw[D+col]))*fp(w1[size_t(ids[j])*R+col]);
            const double expected=1/(1+std::exp(-z));assert(std::isfinite(prob[j])&&std::abs(prob[j]-expected)<2e-6);
        }}
    };
    // Matching full/shortlist chain with the true biased winner outside a
    // base-only shortlist and alternating previous-token embeddings.
    std::fill(weights.begin(),weights.end(),bf(1.f));std::fill(weights.end()-D,weights.end(),bf(-1.f));
    for(int row=0;row<V;++row)w1[size_t(row)*R]=bf(1.f);
    w1[size_t(V-1)*R]=bf(0.f);w1[size_t(V-1)*R+1]=bf(1.f);w1[size_t(17)*R]=bf(1.f);
    w2[size_t(V-1)*R]=bf(16384.f);w2[size_t(17)*R+1]=bf(16384.f);
    std::fill(hidden.begin()+D,hidden.end(),1.f);upload();
    const auto sized=dspark_size_head_graph(dw,head,2,DSparkHeadGraphMode::greedy_chain,
        true,false,ggml_backend_get_default_buffer_type(backend),packed,1024);
    assert(sized.arena_bytes>0&&sized.pinned_stage_bytes>0);
    for(int q:{2,3,5}){std::vector<int32_t> full,fast,off;std::vector<float> reference,actual,unused;
        run(q,0,true,full,reference);
        for(int k:{1024,4096,1024}){run(q,k,true,fast,actual);assert(full==fast);for(size_t j=0;j<actual.size();++j)assert(actual[j]==reference[j]);run(q,k,false,off,unused);assert(off==fast);}
    }
    // Measure the same two-proposal pipeline, warmed per cached mode. Trace
    // dispatch proof is active in both modes; no kernel is replaced by a mock.
    double times[2]{};
    for(int mode:{0,1,1,0}){std::vector<int32_t>ids;std::vector<float>prob;
        for(int repeat=0;repeat<18;++repeat){double t=now();run(3,1024,mode!=0,ids,prob);if(repeat>=3)times[mode]+=now()-t;}
    }
    times[0]/=30;times[1]/=30;
    printf("shortlist_two_proposals vocab=%d confidence_off_ms=%.6f confidence_on_ms=%.6f overhead_ms=%.6f trace_dispatches=%zu\n",V,times[0],times[1],times[1]-times[0],shortlist_dispatches.load());
    // Force genuine coarse/full disagreement without corrupting the packed
    // table. One large BF16 spike wins the exact head, but its row-mean sign
    // coarse score is below every ordinary row. Confidence depth2 MUST use
    // the actual approximate first ID, not the full-head teacher-chain ID.
    std::fill(weights.begin(),weights.end(),bf(1.f));
    // Unique ordinary winner avoids depending on approximate boundary-tie
    // membership/CTA scheduling when comparing confidence on versus off.
    std::fill(weights.begin()+17*D,weights.begin()+18*D,bf(2.f));
    std::fill(weights.end()-D,weights.end(),bf(-.1f));weights[size_t(V-1)*D]=bf(2048.f);
    std::fill(w1.begin(),w1.end(),bf(0.f));std::fill(w2.begin(),w2.end(),bf(0.f));
    for(int row=0;row<V;++row)w1[size_t(row)*R]=bf(1.f);
    w1[size_t(V-1)*R]=bf(0.f);w1[size_t(V-1)*R+1]=bf(1.f);
    std::fill(hidden.begin(),hidden.end(),0.f);for(int row=1;row<6;++row)hidden[row*D]=1.f;upload();
    std::vector<int32_t>full,fast;std::vector<float>reference,actual;
    run(3,0,true,full,reference);run(3,1024,true,fast,actual);
    std::vector<int32_t>without_confidence;std::vector<float>unused;run(3,1024,false,without_confidence,unused);assert(fast==without_confidence);
    assert(full[1]==V-1&&fast[1]!=full[1]);assert(std::abs(actual[1]-reference[1])>.05f);
    printf("divergence full_first=%d shortlist_first=%d confidence_depth2_full=%.7f shortlist=%.7f\n",full[1],fast[1],reference[1],actual[1]);
    dspark_release_thread_runtime_cache();ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
    puts("PASS actual1K shortlist+scalarconfidence, independentCPUactualprevious-ID oracle, q2/3/5cachetoggles and divergent proposalchain; targetunchanged");
}
