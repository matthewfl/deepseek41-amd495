// Compile the real graph helpers so the reference is the ORIGINAL cached FFN
// graph definition, not a second copy of its equations or the new count1 API.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/packed_prefill_ffn_graph.h"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include <random>
using namespace luce::common;
#define HIP_CHECK(x) do { const auto code=(x); if(code!=hipSuccess) { std::fprintf(stderr,"HIP %s\n",hipGetErrorString(code));std::abort(); } } while(0)
namespace {
constexpr int D=5120,H=2304,E=384,R=6,S=4;
int rows_for(int s){const char*v=std::getenv("DS41_PACKED_SHARED_ROWS");return v?std::atoi(v):96+s;}
void need(bool ok,const char *what) { if(!ok){std::fprintf(stderr,"FAIL %s\n",what);std::abort();} }
struct CompactPayload {
    std::vector<void*> allocations;
    std::vector<uint64_t> pointers=std::vector<uint64_t>(6*E);
    // Same bounded IQ2_XXS GU/Q2_K generator as prefill_ffn_four_chunks.cpp:
    // distinct expert scales/codes and allocation identities, no model payload.
    void initialize(std::mt19937 &rng) {
        for(int projection=0;projection<3;++projection) {
            const auto type=projection==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
            const size_t bytes=ggml_row_size(type,projection==2?H:D)*(projection==2?D:H);
            const size_t block=ggml_type_size(type);
            std::vector<uint8_t> codes(bytes);for(auto &v:codes)v=uint8_t(rng());
            for(int expert=0;expert<E;++expert) {
                const auto scale=ggml_fp32_to_fp16(.0005f+expert*.0000005f+projection*.00001f);
                const auto minimum=ggml_fp32_to_fp16(.0002f+expert*.0000002f);
                for(size_t at=0;at<bytes;at+=block) {
                    std::memcpy(codes.data()+at+(projection==2?80:0),&scale,2);
                    if(projection==2)std::memcpy(codes.data()+at+82,&minimum,2);
                    codes[at+(projection==2?16:2)]^=uint8_t(expert);
                    codes[at+(projection==2?17:3)]^=uint8_t(expert>>8);
                }
                void *device=nullptr;HIP_CHECK(hipMalloc(&device,bytes));
                HIP_CHECK(hipMemcpy(device,codes.data(),bytes,hipMemcpyHostToDevice));
                allocations.push_back(device);pointers[projection*E+expert]=uint64_t(device);
                for(size_t at=0;at<bytes;at+=block) {
                    codes[at+(projection==2?16:2)]^=uint8_t(expert);
                    codes[at+(projection==2?17:3)]^=uint8_t(expert>>8);
                }
            }
        }
    }
    std::vector<uint64_t> native_table(int hot,std::mt19937 &rng) {
        auto table=pointers;
        for(int expert=0;expert<hot;++expert)for(int projection=0;projection<3;++projection) {
            const int k=projection==2?H:D,m=projection==2?D:H;
            for(int scale=0;scale<2;++scale) {
                std::vector<uint8_t> bytes(size_t(k)*m/(scale?32:2),116);
                if(!scale)for(auto &v:bytes)v=uint8_t(rng());
                void *device=nullptr;HIP_CHECK(hipMalloc(&device,bytes.size()));
                HIP_CHECK(hipMemcpy(device,bytes.data(),bytes.size(),hipMemcpyHostToDevice));
                allocations.push_back(device);table[(projection+3*scale)*E+expert]=uint64_t(device);
            }
        }
        return table;
    }
    ~CompactPayload(){for(auto *p:allocations)HIP_CHECK(hipFree(p));}
};
std::vector<uint64_t> journal(uint64_t hash,uint64_t position) {
    std::vector<uint64_t> words(2*E+sizeof(ds41_sample_tail)/8,0);
    auto *tail=reinterpret_cast<ds41_sample_tail*>(words.data()+2*E);
    tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->request_hash=hash;
    tail->base_position=position;tail->epoch=37;tail->cadence=32;return words;
}
template<class T> std::vector<T> read(ggml_tensor *t) {
    std::vector<T> v(ggml_nbytes(t)/sizeof(T));ggml_backend_tensor_get(t,v.data(),0,ggml_nbytes(t));return v;
}
void equal_floats(const std::vector<float>&a,const std::vector<float>&b,const char *label,bool geometry_tolerance=false) {
    need(a.size()==b.size(),"float shape");double error=0,energy=0,maxabs=0;
    for(size_t i=0;i<a.size();++i){need(std::isfinite(a[i])&&std::isfinite(b[i]),"finite output");
        const double d=double(a[i])-b[i];error+=d*d;energy+=double(b[i])*b[i];maxabs=std::max(maxabs,std::abs(d));}
    need(energy>1e-20,"nonzero reference signal");
    std::printf("CHECK %s NMSE=%.12g maxabs=%.12g bitexact=%d\n",label,error/std::max(energy,1e-30),maxabs,a==b);
    if(!geometry_tolerance)need(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0,"full bitwise numerical equality");
    else {double peak=0;for(float v:b)peak=std::max(peak,std::abs(double(v)));
        need(error/std::max(energy,1e-30)<=2e-5 && maxabs<=.02*peak+1e-6,"bounded shared GEMM geometry error");}
}
void check_journal(const std::vector<uint64_t> &words,int rows,
                   const std::vector<int32_t> &ids,const std::vector<float> &routing,
                   const std::vector<float> &normalized,const std::vector<uint8_t> &formats,uint64_t hash,uint64_t position) {
    const auto *tail=reinterpret_cast<const ds41_sample_tail*>(words.data()+2*E);
    need(tail->magic==DS41_SAMPLE_MAGIC&&tail->enabled==1&&tail->counter==uint64_t(rows)&&
         tail->request_hash==hash&&tail->base_position==position&&tail->epoch==37&&tail->cadence==32,"journal header");
    std::vector<uint64_t> histogram(E);
    for(int row=0;row<rows;++row)for(int route=0;route<R;++route) {
        const int i=row*R+route;need(ids[i]>=0&&ids[i]<E,"route range");
        for(int j=0;j<route;++j)need(ids[row*R+j]!=ids[i],"unique routes");
        if(routing[i]!=0.f)++histogram[size_t(ids[i])];
    }
    for(int expert=0;expert<E;++expert)need(words[expert]==histogram[expert]&&words[E+expert]==(formats[expert]==4?histogram[expert]:0),"independent route histogram/native count");
    const uint64_t first=(hash%32+32-position%32)%32;
    const uint64_t due=first<uint64_t(rows)?1+(uint64_t(rows)-1-first)/32:0;
    need(tail->dropped==(due>2?due-2:0),"journal due/drop count");
    for(const auto &record:tail->records)if(record.sequence) {
        need(record.request_hash==hash&&record.precision_epoch==37&&record.position>=position&&record.position<position+rows,"sample identity");
        const size_t row=size_t(record.position-position);
        need(record.sequence==row+1&&record.position%32==hash%32,"sample sequence/cadence");
        need(!std::memcmp(record.values,normalized.data()+row*D,D*sizeof(float)),"sample normalized values");
        for(int r=0;r<R;++r)need(record.ids[r]==ids[row*R+r]&&record.routing[r]==routing[row*R+r]&&record.formats[r]==formats[size_t(record.ids[r])],"sample routes/formats");
    }
}
}
int main(int argc,char **argv) {
    if(argc!=2||std::strcmp(argv[1],"--run")){std::fprintf(stderr,"Explicit --run and GPU release required\n");return 2;}
    auto backend=ggml_backend_cuda_init(0);need(backend,"backend");ggml_backend_cuda_set_graphs_disabled_override(true);
    auto stream=static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    std::mt19937 rng(495);CompactPayload payload;payload.initialize(rng);
    DeepSeek4Weights w;w.n_layer=1;w.n_embd=D;w.n_expert=E;w.n_expert_used=R;w.n_ff_exp=H;
    w.n_hash_layer=0;w.layers.resize(1);w.ctx=ggml_init({4u<<20,nullptr,true});need(w.ctx,"weights metadata");
    const bool mxfp8=std::getenv("DS41_PACKED_SHARED_MXFP8");
    const auto shared_type=mxfp8?GGML_TYPE_MXFP8:GGML_TYPE_F16;
    auto &L=w.layers[0];L.ffn_norm=ggml_new_tensor_1d(w.ctx,GGML_TYPE_F32,D);
    L.ffn_gate_inp=ggml_new_tensor_2d(w.ctx,GGML_TYPE_F32,D,E);
    L.ffn_exp_probs_b=ggml_new_tensor_1d(w.ctx,GGML_TYPE_F32,E);
    L.ffn_gate_shexp=ggml_new_tensor_2d(w.ctx,shared_type,D,H);
    L.ffn_up_shexp=ggml_new_tensor_2d(w.ctx,shared_type,D,H);
    L.ffn_down_shexp=ggml_new_tensor_2d(w.ctx,shared_type,H,D);
    L.adaptive_expert_pointers=ggml_new_tensor_2d(w.ctx,GGML_TYPE_I64,E,6);
    L.adaptive_expert_formats=ggml_new_tensor_1d(w.ctx,GGML_TYPE_I8,E);
    // Only marks the layer as hash-routed; actual selected IDs are caller input.
    auto *hash_marker=ggml_new_tensor_2d(w.ctx,GGML_TYPE_I32,6,128);
    auto weights_buffer=ggml_backend_alloc_ctx_tensors(w.ctx,backend);need(weights_buffer,"weights allocation");
    for(auto *t:{L.ffn_norm,L.ffn_gate_inp,L.ffn_exp_probs_b}) {
        std::vector<float> v(ggml_nelements(t));for(size_t i=0;i<v.size();++i)
            v[i]=t==L.ffn_norm?.9f+float(i%113)*.001f:float(int(rng()%2001)-1000)*(t==L.ffn_gate_inp?.00002f:.000001f);
        ggml_backend_tensor_set(t,v.data(),0,v.size()*4);
    }
    for(auto *t:{L.ffn_gate_shexp,L.ffn_up_shexp,L.ffn_down_shexp}) {
        if(mxfp8){std::vector<uint8_t>bytes(ggml_nbytes(t));
            for(size_t at=0;at<bytes.size();at+=264){for(int j=0;j<8;++j)bytes[at+j]=119;
                for(int j=8;j<264;++j)bytes[at+j]=uint8_t((rng()%2?128:0)|uint8_t(48+rng()%24));}
            ggml_backend_tensor_set(t,bytes.data(),0,bytes.size());continue;}
        std::vector<ggml_fp16_t> v(ggml_nelements(t));for(auto &x:v)x=ggml_fp32_to_fp16(float(int(rng()%2001)-1000)*.00002f);
        ggml_backend_tensor_set(t,v.data(),0,v.size()*2);
    }
    std::vector<uint8_t> formats(E,16);ggml_backend_tensor_set(L.adaptive_expert_pointers,payload.pointers.data(),0,payload.pointers.size()*8);
    ggml_backend_tensor_set(L.adaptive_expert_formats,formats.data(),0,formats.size());
    const auto native_pointers=payload.native_table(3,rng);
    const auto original_bias=read<float>(L.ffn_exp_probs_b);
    for(int scenario=0;scenario<4;++scenario)
    for(int members=std::getenv("DS41_PACKED_SHARED_ALL_COUNTS")?1:S;members<=S;++members) {
        const bool hash=scenario%2,mixed=scenario>=2;
        std::fill(formats.begin(),formats.end(),16);
        if(mixed)for(int e=0;e<3;++e)formats[e]=4;
        const auto &table=mixed?native_pointers:payload.pointers;
        ggml_backend_tensor_set(L.adaptive_expert_pointers,table.data(),0,table.size()*8);
        ggml_backend_tensor_set(L.adaptive_expert_formats,formats.data(),0,formats.size());
        auto bias=original_bias;if(mixed)for(int e=0;e<3;++e)bias[e]+=2.f;
        ggml_backend_tensor_set(L.ffn_exp_probs_b,bias.data(),0,bias.size()*4);
        w.n_hash_layer=hash?1:0;L.ffn_gate_tid2eid=hash?hash_marker:nullptr;
        auto *ctx=ggml_init({16u<<20,nullptr,true});need(ctx,"packed metadata");
        auto *graph=ggml_new_graph_custom(ctx,4096,false);
        std::array<PackedPrefillFfnSegment,S> segments{};
        std::array<ggml_tensor*,S> reference_journals{};
        auto owner=std::make_shared<int>(1),version=std::make_shared<int>(37);
        std::array<std::vector<float>,S> inputs;
        std::array<std::vector<int32_t>,S> selected;
        for(int s=0;s<members;++s) {
            const int rows=rows_for(s);segments[s]={ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,rows),
                hash?ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,rows):nullptr,
                ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*E+sizeof(ds41_sample_tail)/8),
                uint64_t(100+s),uint64_t(8192+s*1024),owner};
            reference_journals[s]=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*E+sizeof(ds41_sample_tail)/8);
            inputs[s].resize(size_t(D)*rows);for(auto &v:inputs[s])v=float(int(rng()%2001)-1000)*.0005f;
            if(hash){selected[s].resize(R*rows);for(int t=0;t<rows;++t)for(int r=0;r<R;++r)
                selected[s][t*R+r]=mixed?(r<3?r:3+(t*3+r-3+s*17)%(E-3)):(t*R+r+s*17)%E;}
        }
        auto packed=deepseek4_define_packed_prefill_ffn(ctx,graph,w,0,segments.data(),size_t(members),version);
        auto *packed_shared=packed.producer->src[6];ggml_set_output(packed_shared);
        int shared_gemms=0;for(int n=0;n<ggml_graph_n_nodes(graph);++n){auto*t=ggml_graph_node(graph,n);
            if(t->op==GGML_OP_MUL_MAT&&(t->src[0]==L.ffn_gate_shexp||t->src[0]==L.ffn_up_shexp||t->src[0]==L.ffn_down_shexp))++shared_gemms;}
        need(shared_gemms==3,"exactly one shared gate/up/down branch");
        std::printf("PACKED_SHARED rows=%lld shared_gemms=%d nodes=%d metadata_bytes=%zu type=%s\n",(long long)packed_shared->ne[1],shared_gemms,ggml_graph_n_nodes(graph),ggml_used_mem(ctx),mxfp8?"MXFP8":"F16");
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);need(buffer,"packed graph allocation");
        std::array<DeepSeek4CachedDecodeFfnGraph,S> reference;
        for(int s=0;s<members;++s) {
            need(ds4_define_prefill_ffn(reference[s],w,L,0,rows_for(s),hash,reference_journals[s]),"original cached FFN definition");
            // Retain diagnostic intermediates before planning; no equation or
            // operator dispatch changes relative to the original cached graph.
            for(int source:{1,2,3})ggml_set_output(reference[s].capture_completion->src[source]);
            need(reference[s].sg.hidden_states->op==GGML_OP_DS41_BULK_FFN,"reference bulk output");
            ggml_set_output(reference[s].sg.hidden_states->src[6]);
            reference[s].backend=backend;
            reference[s].sg.alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            need(quality_alloc_graph(reference[s].sg.alloc,reference[s].sg.gf),"reference allocation");
            ggml_backend_tensor_set(segments[s].input,inputs[s].data(),0,inputs[s].size()*4);
            ggml_backend_tensor_set(reference[s].sg.inp_embed,inputs[s].data(),0,inputs[s].size()*4);
            if(hash){ggml_backend_tensor_set(segments[s].hash_ids,selected[s].data(),0,selected[s].size()*4);
                ggml_backend_tensor_set(reference[s].hash_ids,selected[s].data(),0,selected[s].size()*4);}
            const auto init=journal(segments[s].request_hash,segments[s].first_position);
            ggml_backend_tensor_set(segments[s].journal,init.data(),0,init.size()*8);
            ggml_backend_tensor_set(reference_journals[s],init.data(),0,init.size()*8);
            need(ggml_backend_graph_compute(backend,reference[s].sg.gf)==GGML_STATUS_SUCCESS,"reference compute");
        }
        need(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"packed compute");ggml_backend_synchronize(backend);
        auto validate=[&](const char *phase) {
            for(int s=0;s<members;++s) {
                char label[128];std::snprintf(label,sizeof(label),"%s routing=%s formats=%s member=%d",phase,hash?"hash":"learned",mixed?"mixed4_16":"compact16",s);
                equal_floats(read<float>(packed.outputs[s]),read<float>(reference[s].sg.hidden_states),label,true);
                auto all_shared=read<float>(packed_shared);size_t first=0;for(int j=0;j<s;++j)first+=size_t(rows_for(j))*D;
                std::vector<float>slice(all_shared.begin()+first,all_shared.begin()+first+size_t(rows_for(s))*D);
                equal_floats(slice,read<float>(reference[s].sg.hidden_states->src[6]),"shared output",true);
                auto *ref_capture=reference[s].capture_completion;
                equal_floats(read<float>(packed.normalized[s]),read<float>(ref_capture->src[1]),"normalized input");
                need(read<int32_t>(packed.ids[s])==read<int32_t>(ref_capture->src[2]),"selected IDs exact");
                equal_floats(read<float>(packed.routing[s]),read<float>(ref_capture->src[3]),"routing weights");
                const auto actual=read<uint64_t>(segments[s].journal),expected=read<uint64_t>(reference_journals[s]);
                need(actual==expected,"entire per-member journal bitwise");
                uint64_t native=0;for(int e=0;e<E;++e)native+=actual[E+e];
                need(mixed?native>0:native==0,"observed native precision coverage");
                check_journal(actual,rows_for(s),read<int32_t>(packed.ids[s]),read<float>(packed.routing[s]),
                    read<float>(packed.normalized[s]),formats,segments[s].request_hash,segments[s].first_position);
                need(read<int32_t>(packed.completions[s])[0]==1,"capture completion status");
            }
        };validate("eager");
        // Raw capture proves the whole graph includes all separate capture roots.
        hipGraph_t captured;hipGraphExec_t executable;
        HIP_CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        need(ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS,"graph capture enqueue");
        HIP_CHECK(hipStreamEndCapture(stream,&captured));HIP_CHECK(hipGraphInstantiate(&executable,captured,nullptr,nullptr,0));
        for(int s=0;s<members;++s){const auto init=journal(segments[s].request_hash,segments[s].first_position);
            ggml_backend_tensor_set(segments[s].journal,init.data(),0,init.size()*8);}
        HIP_CHECK(hipGraphLaunch(executable,stream));HIP_CHECK(hipStreamSynchronize(stream));validate("captured replay");
        HIP_CHECK(hipGraphExecDestroy(executable));HIP_CHECK(hipGraphDestroy(captured));
        for(auto &r:reference)r.free();
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
        std::printf("PASS original_cached_FFN_vs_packed routing=%s formats=%s members=%d rows=%d,%d,%d,%d shared_type=%s journals4 independent_histograms capture_replay\n",hash?"hash":"learned",mixed?"mixed4_16":"compact16",members,rows_for(0),rows_for(1),rows_for(2),rows_for(3),mxfp8?"MXFP8":"F16");
    }
    ggml_backend_buffer_free(weights_buffer);ggml_free(w.ctx);w.ctx=nullptr;
    ggml_backend_free(backend);
}
