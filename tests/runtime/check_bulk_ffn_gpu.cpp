// Random-data differential test of grouped mixed-codec FFN against independent
// one-token dispatch. The production operator never falls back to token GEMVs.
#include "ffn_exact_route_replay.h"
#include "deepseek4/serial_bulk_histogram.h"
#include <memory>
#include <filesystem>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-bulk.h"
#include "ggml-quants.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

struct FixturePayloadLease {
    std::vector<void*> allocations;
    ~FixturePayloadLease(){for(auto p:allocations)assert(hipFree(p)==hipSuccess);}
};
static void check_serial_histogram_hook(ggml_backend_t backend,ggml_context*ctx,
        ggml_cgraph*graph,ggml_tensor*bulk,const std::vector<int32_t>&ids,
        const std::vector<uint8_t>&formats,std::shared_ptr<FixturePayloadLease>&owner) {
    using namespace luce::common;
    const int tokens=int(bulk->ne[1]),experts=int(formats.size());
    assert(tokens>=6&&tokens<=8192&&bulk->op==GGML_OP_DS41_BULK_FFN);
    std::vector<int32_t>expected(experts,0);for(auto id:ids){assert(id>=0&&id<experts);++expected[id];}
    std::vector<int>flags;for(int i=0;i<ggml_graph_n_nodes(graph);++i)flags.push_back(ggml_graph_node(graph,i)->flags);
    const int nodes=ggml_graph_n_nodes(graph);
    auto*scratch=bulk->src[5];auto*scratch_data=scratch->data;auto*output_data=bulk->data;
    int inter=0;std::memcpy(&inter,bulk->op_params,sizeof(inter));
    auto layout=ggml_ds41_bulk_layout(bulk->ne[0],inter,6,tokens,experts);
    const auto address=reinterpret_cast<uintptr_t>(scratch->data)+layout.bounds;
    // Real allocated producer addresses, synthetic CPU-only invalid tail.
    auto*guardctx=ggml_init({1u<<20,nullptr,true});assert(guardctx);
    auto*tail=ggml_new_tensor_1d(guardctx,GGML_TYPE_F32,1);
    tail->op=GGML_OP_VIEW;tail->src[0]=bulk;tail->data=reinterpret_cast<void*>(address);
    auto*guardgraph=ggml_new_graph_custom(guardctx,128,false);ggml_build_forward_expand(guardgraph,tail);
    bool rejected=false;try{validate_serial_bulk_histogram_tail(guardgraph,bulk,address,size_t(experts+1)*4);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
    tail->op=GGML_OP_ADD;rejected=false;try{serial_bulk_histogram_producer(guardgraph);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
    ggml_free(guardctx);
    (void)ctx;
    char path[]="/tmp/ds41-serial-histogram-XXXXXX";assert(mkdtemp(path));
    const char*previous=std::getenv("LUCE_DS41_SERIAL_BULK_HIST_DIR");const std::string old=previous?previous:"";
    assert(!std::getenv("LUCE_DS41_SERIAL_BULK_HIST_MIN_POSITION"));
    setenv("LUCE_DS41_SERIAL_BULK_HIST_DIR",path,1);
    // The actual HIP weight allocations are now owned solely by this lease.
    auto proof=owner;std::weak_ptr<FixturePayloadLease>weak=owner;owner.reset();assert(!weak.expired());
    const int layers=std::getenv("DS41_BULK_HISTOGRAM_ALL_LAYERS")?40:1;
    for(int layer=0;layer<layers;++layer) {
        dump_serial_bulk_histogram(backend,graph,layer,65536,tokens,991,65536,7,proof);
        const auto file=std::filesystem::path(path)/("serial-layer"+std::to_string(layer)+".json");
        std::ifstream input(file);assert(input);nlohmann::json metadata;input>>metadata;
        assert(metadata.at("expert_counts").get<std::vector<int32_t>>()==expected);
        assert(metadata.at("formats").get<std::vector<uint8_t>>()==formats);
        assert(metadata.at("epoch")==7&&metadata.at("request_hash")==991&&metadata.at("tokens")==tokens);
        assert(metadata.at("lease_held_through_readback")==true);
        assert(metadata.at("readback_bytes")==size_t(experts+1)*4+formats.size());
        // The production exact-replay parser independently checks route totals.
        const auto parsed=ds41_ffn_replay::parse(metadata);assert(parsed.counts==expected&&parsed.formats==formats);
    }
    // Duplicate claim is a no-op; a new quantum cannot acquire another layer.
    dump_serial_bulk_histogram(backend,graph,0,65536,tokens,991,65536,7,proof);
    dump_serial_bulk_histogram(backend,graph,layers==40?0:1,73728,tokens,991,73728,8,proof);
    size_t files=0;for(const auto&entry:std::filesystem::directory_iterator(path)){assert(entry.is_regular_file());++files;}assert(files==size_t(layers));
    assert(!weak.expired());owner=proof;proof.reset();
    if(previous)setenv("LUCE_DS41_SERIAL_BULK_HIST_DIR",old.c_str(),1);else unsetenv("LUCE_DS41_SERIAL_BULK_HIST_DIR");
    assert(ggml_graph_n_nodes(graph)==nodes&&scratch->data==scratch_data&&bulk->data==output_data);
    for(int i=0;i<nodes;++i)assert(ggml_graph_node(graph,i)->flags==flags[size_t(i)]);
    std::cout<<"serial_histogram_hook=PASS layers="<<layers<<" metadata_dir="<<path<<" marks_unchanged=1 payload_lease=real"<<std::endl;
}
int main(int argc,char **argv) {
    const bool histogram_test=std::getenv("DS41_BULK_HISTOGRAM_TEST")!=nullptr;
    const bool independent_payloads=std::getenv("DS41_BULK_INDEPENDENT_PAYLOADS")!=nullptr;
    const bool segment_test=std::getenv("DS41_BULK_SEGMENT_TEST")!=nullptr;
    const bool bank_test=segment_test||std::getenv("DS41_BULK_PROFILE_TEST")!=nullptr;
    const bool iq1_test=histogram_test||bank_test||std::getenv("DS41_BULK_IQ1_TEST")!=nullptr;
    if(iq1_test)ggml_quantize_init(GGML_TYPE_IQ1_S);
    const int d=argc>1?std::atoi(argv[1]):256;
    const int h=argc>2?std::atoi(argv[2]):256;
    const int t=argc>3?std::atoi(argv[3]):std::getenv("DS41_BULK_TAIL_TEST")?7:128;
    const int e=bank_test?384:8;
    constexpr int r=6;
    const char *replay_path=std::getenv("DS41_BULK_REPLAY_COUNTS");
    const char *exact_path=std::getenv("DS41_BULK_REPLAY_HISTOGRAM");
    if(replay_path&&exact_path)throw std::runtime_error("select one replay mode");
    const bool replay=replay_path||exact_path;
    std::vector<int32_t> exact_routes;
    std::vector<int> replay_formats;
    if(exact_path) {
        if(!bank_test||!independent_payloads||segment_test)throw std::runtime_error("exact replay requires independent profile fixture");
        const auto histogram=ds41_ffn_replay::load(exact_path);
        if(histogram.tokens!=t||histogram.counts.size()!=size_t(e))throw std::runtime_error("exact replay CLI geometry differs from capture");
        // Complete CPU generation + count/uniqueness validation BEFORE backend init.
        exact_routes=ds41_ffn_replay::routes(histogram);
        replay_formats.assign(histogram.formats.begin(),histogram.formats.end());
    }
    std::vector<uint64_t> replay_cumulative;
    if(replay_path) {
        assert(bank_test&&independent_payloads);
        std::ifstream input(replay_path);assert(input);
        uint64_t sum=0;
        for(int expert=0;expert<e;++expert) {
            int id,format;uint64_t count;
            assert(bool(input>>id>>format>>count)&&id==expert);
            assert(format==1||format==4||format==16);
            assert(count<=UINT64_MAX-sum);sum+=count;
            replay_formats.push_back(format);replay_cumulative.push_back(sum);
        }
        std::string extra;assert(!(input>>extra)&&sum);
        assert(std::gcd(uint64_t(7919),uint64_t(r)*std::max(t,8192))==1);
    }

    const int payload_experts=8;
    const int reference_tokens=d==256?t:16;
    assert(d>0&&h>0&&t>=reference_tokens);
    auto backend=ggml_backend_cuda_init(0);
    if (!backend) return 77;
    ggml_init_params params{128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false),nullptr,true};
    auto ctx=ggml_init(params);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,t);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r,t);
    auto routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,r,t);
    auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,t);
    auto ptr=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,bank_test?3*e:e,6);
    auto format=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,bank_test?3*e:e);
    ggml_ds41_bulk_profile_plan plan{};plan.profile=-1;plan.count=4;
    for(int i=0;i<4;++i){plan.ends[i]=(i+1)*t/4;plan.profiles[i]=i%3;}
    auto bulk=segment_test?ggml_ds41_bulk_segmented_ffn(ctx,x,ids,routing,ptr,format,shared,h,10.f,e,&plan)
        :bank_test?ggml_ds41_bulk_profiled_ffn(ctx,x,ids,routing,ptr,format,shared,h,10.f,e,0)
        :ggml_ds41_bulk_ffn(ctx,x,ids,routing,ptr,format,shared,h,10.f);

    auto one_x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,1);
    auto one_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r,1);
    auto one_routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,r,1);
    auto one_shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,1);
    ggml_tensor *reference_banks=nullptr,*reference_formats=nullptr,*reference_rows=nullptr,*reference_journal=nullptr;
    ggml_tensor *one=nullptr;
    if(iq1_test) {
        reference_banks=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,3*e,6);
        reference_formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*e);
        reference_rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,1);
        reference_journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,2*e);
        one=ggml_ds41_profiled_ffn(ctx,one_x,one_ids,one_routing,reference_banks,reference_formats,
            one_shared,h,10.f,e,reference_journal,reference_rows,nullptr,0,0);
        if(!bank_test)bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=GGML_DS41_BULK_ALLOW_IQ1;
    } else one=ggml_ds41_adaptive_ffn(ctx,one_x,one_ids,one_routing,ptr,format,one_shared,h,10.f);
    auto graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,bulk);
    auto reference=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(reference,one);
    ggml_tensor *replay_x=nullptr,*replay_ids=nullptr,*replay_routing=nullptr,*replay_shared=nullptr,*replay_bulk=nullptr;
    ggml_cgraph *replay_graph=nullptr;
    if(replay) {
        assert(!segment_test);
        replay_x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,reference_tokens);
        replay_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r,reference_tokens);
        replay_routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,r,reference_tokens);
        replay_shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,reference_tokens);
        replay_bulk=ggml_ds41_bulk_profiled_ffn(ctx,replay_x,replay_ids,replay_routing,ptr,format,
            replay_shared,h,10.f,e,0);
        replay_bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=GGML_DS41_BULK_ALLOW_IQ1;
        replay_graph=ggml_new_graph_custom(ctx,128,false);
        ggml_build_forward_expand(replay_graph,replay_bulk);
    }
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    std::mt19937 random(495),replay_weight_random(495);
    // Preserve the old 2048-row weight stream at every replay size. Inputs
    // use their own common prefix, so batch scaling does not change weights.
    if(replay)replay_weight_random.discard(size_t(d)*2048);
    auto &payload_random=replay?replay_weight_random:random;
    auto payload_owner=std::make_shared<FixturePayloadLease>();
    auto&allocations=payload_owner->allocations;
    std::vector<uint64_t> table(e*6);
    std::vector<float> inputs(d*t),shared_values(d*t),weights(r*t);
    std::vector<int32_t> selected(r*t);
    for(auto &v:inputs) v=(int(random()%2001)-1000)*.0005f;
    for(auto &v:shared_values) v=0.f;
    for(int token=0;token<t;++token) for(int route=0;route<r;++route) {
        selected[token*r+route]=(token+route)%e;
        weights[token*r+route]=route==5?0.f:.2f;
    }
    if(replay_path)for(size_t i=0;i<selected.size();++i) {
        // Approximate weighted marginals, permuted across tokens. Counts are
        // sampled, not exact; no real co-occurrence/model values. Reference uses the
        // same routes. All six routes contribute in the traffic probe.
        const uint64_t master_routes=uint64_t(r)*std::max(t,8192);
        const uint64_t position=((i*7919)%master_routes)*replay_cumulative.back()/master_routes;
        selected[i]=int(std::upper_bound(replay_cumulative.begin(),replay_cumulative.end(),position)-replay_cumulative.begin());
        weights[i]=1.f/r;
    }
    if(exact_path) {
        selected=exact_routes;
        std::fill(weights.begin(),weights.end(),1.f/r);
        std::cout<<"exact_occupancy_replay=1 tokens="<<t<<" experts="<<e
                 <<" routes="<<selected.size()<<" distinct_per_token=1 activation_semantics=synthetic"<<std::endl;
    }
    if(bank_test&&!independent_payloads)for(int token=0;token<t;++token) {
        selected[token*r+3]=e-2;
        selected[token*r+4]=e-1; // bank2 ID1151 must survive the >1024 scan
    }
    auto upload=[&](const std::vector<unsigned char>& bytes) {
        void *p=nullptr;
        assert(hipMalloc(&p,bytes.size())==hipSuccess);
        assert(hipMemcpy(p,bytes.data(),bytes.size(),hipMemcpyHostToDevice)==hipSuccess);
        allocations.push_back(p); return uint64_t(reinterpret_cast<uintptr_t>(p));
    };
    // Every expert has native FP4 and compact IQ2/Q2 representations, independently
    // generated. Switching codecs must immediately use the pointer table supplied.
    std::vector<uint64_t> native(e*6),compact(e*6);
    for(int expert=0;expert<payload_experts;++expert) for(int slot=0;slot<3;++slot) {
        std::vector<unsigned char> fp4(d*h/2),scales(d*h/32,121);
        for(auto &v:fp4) v=static_cast<unsigned char>(payload_random());
        native[slot*e+expert]=upload(fp4);
        native[(slot+3)*e+expert]=upload(scales);
        auto type=slot==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
        std::vector<unsigned char> quant(ggml_row_size(type,d)*h);
        for(auto &v:quant) v=static_cast<unsigned char>(payload_random());
        auto scale=ggml_fp32_to_fp16(.002f);
        auto block=ggml_type_size(type);
        for(size_t at=0;at<quant.size();at+=block) {
            size_t offset=slot==2?block-4:0;
            std::memcpy(quant.data()+at+offset,&scale,2);
            if(slot==2)std::memcpy(quant.data()+at+block-2,&scale,2);
        }
        compact[slot*e+expert]=upload(quant);
    }
    // Exercise the deployed 384-expert/1152-descriptor geometry without
    // encoding a full model: payload replicas keep this fixture small.
    for(int expert=payload_experts;expert<e;++expert)for(int slot=0;slot<6;++slot) {
        native[slot*e+expert]=native[slot*e+expert%payload_experts];
        compact[slot*e+expert]=compact[slot*e+expert%payload_experts];
    }
    std::vector<uint64_t>iq1(e*6);
    if(iq1_test) {
        std::normal_distribution<float> distribution(0.f,.05f);
        for(int expert=0;expert<payload_experts;++expert)for(int slot=0;slot<3;++slot) {
            const int cols=slot==2?h:d, rows=slot==2?d:h;
            std::vector<float> values(size_t(rows)*cols),importance(cols,1.f);
            for(auto &value:values)value=distribution(payload_random);
            std::vector<unsigned char> packed(size_t(rows)*ggml_row_size(GGML_TYPE_IQ1_S,cols));
            assert(ggml_quantize_chunk(GGML_TYPE_IQ1_S,values.data(),packed.data(),0,rows,cols,importance.data())==packed.size());
            iq1[slot*e+expert]=upload(packed);
        }
        for(int expert=payload_experts;expert<e;++expert)for(int slot=0;slot<6;++slot)
            iq1[slot*e+expert]=iq1[slot*e+expert%payload_experts];
        ds41_sample_row row{991,65536,1,1,1};std::vector<uint64_t> zero(2*e);
        ggml_backend_tensor_set(reference_rows,&row,0,sizeof(row));
        ggml_backend_tensor_set(reference_journal,zero.data(),0,zero.size()*8);
    }
    // Optional traffic probe: preserve the differential oracle's values, but
    // give every expert independent addresses. The ordinary small fixture keeps
    // aliases; do not interpret its timing as full-layer weight traffic.
    size_t replicated_bytes=0;
    if(independent_payloads) {
        auto replicate=[&](std::vector<uint64_t>& payload,int codec) {
            for(int expert=payload_experts;expert<e;++expert)for(int slot=0;slot<6;++slot) {
                if(!payload[slot*e+expert])continue;
                const int cols=slot%3==2?h:d,rows=slot%3==2?d:h;
                const size_t bytes=codec==4?size_t(rows)*cols/(slot<3?2:32):
                    size_t(rows)*ggml_row_size(codec==1?GGML_TYPE_IQ1_S:
                        slot==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS,cols);
                void *copy=nullptr;
                assert(hipMalloc(&copy,bytes)==hipSuccess);
                assert(hipMemcpy(copy,reinterpret_cast<const void*>(payload[slot*e+expert]),
                    bytes,hipMemcpyDeviceToDevice)==hipSuccess);
                allocations.push_back(copy);payload[slot*e+expert]=uint64_t(reinterpret_cast<uintptr_t>(copy));
                replicated_bytes+=bytes;
            }
        };
        replicate(native,4);replicate(compact,16);
        if(iq1_test)replicate(iq1,1);
    }
    std::cout<<"independent_payloads="<<independent_payloads<<" replicated_bytes="<<replicated_bytes<<std::endl;
    ggml_backend_tensor_set(x,inputs.data(),0,inputs.size()*4);
    ggml_backend_tensor_set(shared,shared_values.data(),0,shared_values.size()*4);
    ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);
    ggml_backend_tensor_set(routing,weights.data(),0,weights.size()*4);
    const auto profile_format=[&](int profile,int expert) {
        if(replay&&profile==0)return replay_formats[expert];
        // FULL active residency mixes all three formats. Requested low tiers
        // may still alias native FP4 while their specific payload is pending.
        return profile==0 ? (expert%3==0?1:expert%3==1?16:4) :
            profile==1&&expert%2==0 ? 1 : expert%4==3 ? 4 : 16;
    };
    const auto payload_for=[&](int format)->const std::vector<uint64_t>& {
        return format==1?iq1:format==4?native:compact;
    };
    if(histogram_test)assert(!bank_test&&!replay&&!segment_test);
    for(int scenario=histogram_test?3:0;scenario<(histogram_test?4:(replay?1:!bank_test&&iq1_test?4:3));++scenario) {
      std::vector<float> first_compact_result;
      const auto expert_policies=bank_test?std::vector<int>{GGML_DS41_BULK_ALLOW_IQ1}:!iq1_test?std::vector<int>{0}:scenario==3?std::vector<int>{1}:scenario==1?std::vector<int>{0,1,2,3}:std::vector<int>{1,3};
      for(int expert_policy : expert_policies) {
      bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=expert_policy;
      if(segment_test) {
        const int profiles[3][4]={{0,1,2,1},{1,2,1,2},{0,2,0,2}};
        for(int i=0;i<4;++i) {
            plan.profiles[i]=profiles[scenario][i];
            bulk->op_params[GGML_DS41_BULK_SEGMENT_PROFILE_PARAM+i]=plan.profiles[i];
        }
      } else if(bank_test) {
        bulk->op_params[GGML_DS41_BULK_PROFILE_PARAM]=scenario;
        ds41_sample_row row{991,65536,1,1,uint64_t(scenario)};
        ggml_backend_tensor_set(reference_rows,&row,0,sizeof(row));
      }
      for(int policy : (argc>4 && std::atoi(argv[4])==-1 ? std::vector<int>{128,65,96} : std::vector<int>{argc>4?std::atoi(argv[4]):0})) {
        bulk->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM] = policy;
        std::vector<uint8_t> formats(e);
        for(int expert=0;expert<e;++expert) {
            // Independent CPU oracle chooses actual ready residency for each bank.
            if(bank_test) {
                formats[expert]=profile_format(scenario,expert);
                for(int slot=0;slot<6;++slot)table[slot*e+expert]=payload_for(formats[expert])[slot*e+expert];
            } else {
                bool fp4=scenario==0||(scenario==2&&expert%2==0);
                formats[expert]=scenario==3?(expert%3==0?1:expert%3==1?16:4):fp4?(iq1_test?1:4):16;
                for(int slot=0;slot<6;++slot)table[slot*e+expert]=
                    (formats[expert]==1?iq1:formats[expert]==4?native:compact)[slot*e+expert];
            }
        }
        if(bank_test) {
            std::vector<uint64_t> banks(18*e);std::vector<uint8_t> codecs(3*e);
            for(int bank=0;bank<3;++bank)for(int expert=0;expert<e;++expert) {
                codecs[bank*e+expert]=profile_format(bank,expert);
                for(int slot=0;slot<6;++slot)banks[slot*3*e+bank*e+expert]=payload_for(codecs[bank*e+expert])[slot*e+expert];
            }
            ggml_backend_tensor_set(ptr,banks.data(),0,banks.size()*8);
            ggml_backend_tensor_set(format,codecs.data(),0,codecs.size());
        } else {
            ggml_backend_tensor_set(ptr,table.data(),0,table.size()*8);
            ggml_backend_tensor_set(format,formats.data(),0,formats.size());
        }
        if(iq1_test&&!segment_test) {
            std::vector<uint64_t> banks(18*e);std::vector<uint8_t> codecs(3*e);
            for(int bank=0;bank<3;++bank)for(int expert=0;expert<e;++expert) {
                codecs[bank*e+expert]=formats[expert];
                for(int slot=0;slot<6;++slot)banks[slot*3*e+bank*e+expert]=table[slot*e+expert];
            }
            ggml_backend_tensor_set(reference_banks,banks.data(),0,banks.size()*8);
            ggml_backend_tensor_set(reference_formats,codecs.data(),0,codecs.size());
        }
        assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if(histogram_test)check_serial_histogram_hook(backend,ctx,graph,bulk,selected,formats,payload_owner);
        auto start=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<5;++repeat)assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const double milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5;
        std::vector<float> actual(d*t),expected(d*t);
        ggml_backend_tensor_get(bulk,actual.data(),0,actual.size()*4);
        if(iq1_test) {
            if(first_compact_result.empty())first_compact_result=actual;
            else assert(actual==first_compact_result); // omitting native work is numerically exact
        }
        int last_profile=-1;
        for(int token=0;token<reference_tokens;++token) {
            if(segment_test) {
                int segment=0;while(token>=plan.ends[segment])++segment;
                const int profile=plan.profiles[segment];
                if(profile!=last_profile) {
                    // CPU oracle picks actual payloads, then replicates them in
                    // every reference bank. A wrong GPU bank cannot self-validate.
                    std::vector<uint64_t> banks(18*e);std::vector<uint8_t> codecs(3*e);
                    for(int bank=0;bank<3;++bank)for(int expert=0;expert<e;++expert) {
                        codecs[bank*e+expert]=profile_format(profile,expert);
                        for(int slot=0;slot<6;++slot)banks[slot*3*e+bank*e+expert]=payload_for(codecs[bank*e+expert])[slot*e+expert];
                    }
                    ggml_backend_tensor_set(reference_banks,banks.data(),0,banks.size()*8);
                    ggml_backend_tensor_set(reference_formats,codecs.data(),0,codecs.size());
                    ds41_sample_row row{991,uint64_t(65536+token),1,1,uint64_t(profile)};
                    ggml_backend_tensor_set(reference_rows,&row,0,sizeof(row));
                    last_profile=profile;
                }
            }
            ggml_backend_tensor_set(one_x,inputs.data()+token*d,0,d*4);
            ggml_backend_tensor_set(one_shared,shared_values.data()+token*d,0,d*4);
            ggml_backend_tensor_set(one_ids,selected.data()+token*r,0,r*4);
            ggml_backend_tensor_set(one_routing,weights.data()+token*r,0,r*4);
            assert(ggml_backend_graph_compute(backend,reference)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(one,expected.data()+token*d,0,d*4);
        }
        double cross_policy_error=0,cross_policy_energy=0;
        if(replay) {
            // The legacy GEMV reference quantizes compact activations to Q8;
            // bulk uses BF16. Preserve that diagnostic, but compare batch-size
            // execution against the SAME production numerical policy.
            for(size_t i=0;i<size_t(d)*reference_tokens;++i) {
                cross_policy_error+=std::pow(double(actual[i])-expected[i],2);
                cross_policy_energy+=double(expected[i])*expected[i];
            }
            ggml_backend_tensor_set(replay_x,inputs.data(),0,size_t(d)*reference_tokens*4);
            ggml_backend_tensor_set(replay_ids,selected.data(),0,size_t(r)*reference_tokens*4);
            ggml_backend_tensor_set(replay_routing,weights.data(),0,size_t(r)*reference_tokens*4);
            ggml_backend_tensor_set(replay_shared,shared_values.data(),0,size_t(d)*reference_tokens*4);
            assert(ggml_backend_graph_compute(backend,replay_graph)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(replay_bulk,expected.data(),0,size_t(d)*reference_tokens*4);
        }
        double error=0,energy=0;
        for(size_t i=0;i<size_t(d)*reference_tokens;++i) {
            assert(std::isfinite(actual[i])&&std::isfinite(expected[i]));
            error+=std::pow(double(actual[i])-expected[i],2);
            energy+=double(expected[i])*expected[i];
        }
        double nmse=error/std::max(energy,1e-20);
        if(replay) {
            std::cout<<"BF16_batch_reference_nmse="<<nmse
                     <<" gemv_cross_policy_nmse="<<cross_policy_error/std::max(cross_policy_energy,1e-20)<<std::endl;
            assert(nmse<1e-8);
        }

        if(bank_test) {
            std::vector<int32_t> unchanged(selected.size());
            ggml_backend_tensor_get(ids,unchanged.data(),0,unchanged.size()*4);
            assert(unchanged==selected);
        }
        std::cout<<"segmented="<<segment_test<<" experts="<<e<<" banked="<<bank_test<<" iq1="<<iq1_test<<" expert_policy="<<expert_policy<<" scenario="<<scenario<<" threshold="<<ggml_ds41_bulk_big_threshold(policy)<<" ms="<<milliseconds<<" NMSE="<<nmse<<std::endl;
        // WMMA accumulation and compact BF16 input differ from GEMV accumulation;
        // this is a numerical error screen, not a bitwise identity assertion.
        assert(nmse<.002);
      }
    }
    }
    if(iq1_test&&!bank_test) {
        bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=4;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=0;
        assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        std::vector<float> uncovered(d*t);ggml_backend_tensor_get(bulk,uncovered.data(),0,uncovered.size()*4);
        bool visible=false;for(float value:uncovered)visible|=std::isnan(value);
        assert(visible); // IQ1 routes without permission cannot silently reuse old outputs
    }
    if(segment_test) {
        bulk->op_params[GGML_DS41_BULK_SEGMENT_COUNT_PARAM]=5;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_SEGMENT_COUNT_PARAM]=4;
        bulk->op_params[GGML_DS41_BULK_SEGMENT_END_PARAM]=0;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_SEGMENT_END_PARAM]=plan.ends[0];
        bulk->op_params[GGML_DS41_BULK_SEGMENT_END_PARAM+3]=t-1;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_SEGMENT_END_PARAM+3]=t;
    }
    if(bank_test) {
        bulk->op_params[GGML_DS41_BULK_SEGMENT_COUNT_PARAM]=0;
        bulk->op_params[GGML_DS41_BULK_PROFILE_PARAM]=3;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_PROFILE_PARAM]=2;
        bulk->op_params[GGML_DS41_BULK_PROFILE_EXPERTS_PARAM]=e+1;
        assert(!ggml_backend_supports_op(backend,bulk));
        bulk->op_params[GGML_DS41_BULK_PROFILE_EXPERTS_PARAM]=e;
        bulk->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM]=0;
        assert(!ggml_backend_supports_op(backend,bulk));
    }
    ggml_backend_synchronize(backend);
    payload_owner.reset();
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
}
