#pragma once
// Opt-in diagnostic only. No weight payload export or admission bypass.
#include "ggml.h"
#include "ggml-backend.h"
#include "../../deps/llama.cpp/ggml/src/ggml-ds41-bulk.h"
#include <atomic>
#include <memory>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <cmath>
namespace luce::common {
struct PrefillRosterValidation {
    std::vector<int32_t> counts;
    size_t valid_big=0,valid_small=0;
};
inline PrefillRosterValidation validate_prefill_roster(int tokens,int routes,int experts,int threshold,
        const std::vector<int32_t>&ids,const std::vector<uint8_t>&formats,
        const std::vector<int32_t>&bounds,const std::vector<uint32_t>&big,
        const std::vector<uint32_t>&small) {
    if(tokens<6||tokens>16384||routes<1||routes>32||experts<routes||experts>4096||
       ids.size()!=size_t(tokens)*routes||formats.size()!=size_t(experts)||bounds.size()!=size_t(experts+1)||
       (threshold!=64&&threshold!=65&&threshold!=96&&threshold!=128))throw std::runtime_error("roster dimensions invalid");
    PrefillRosterValidation v;v.counts.resize(experts);
    for(int t=0;t<tokens;t++)for(int r=0;r<routes;r++){
        const int e=ids[size_t(t)*routes+r];if(e<0||e>=experts)throw std::runtime_error("roster expert out of range");
        for(int j=0;j<r;j++)if(ids[size_t(t)*routes+j]==e)throw std::runtime_error("duplicate expert route");
        ++v.counts[e];
    }
    if(bounds[0]!=0||bounds.back()!=tokens*routes)throw std::runtime_error("roster bounds total invalid");
    std::vector<uint32_t> eb,es;
    for(int e=0;e<experts;e++){
        if(formats[e]!=4&&formats[e]!=16)throw std::runtime_error("roster format invalid");
        if(bounds[e+1]-bounds[e]!=v.counts[e])throw std::runtime_error("roster count mismatch");
        const int n=v.counts[e];if(n>=threshold){for(int j=0;j<(n+127)/128;j++)eb.push_back(uint32_t(e)|(uint32_t(j)<<16));}
        else for(int j=0;j<(n+63)/64;j++)es.push_back(uint32_t(e)|(uint32_t(j)<<16));
    }
    auto check=[](const auto&actual,const auto&expected){std::vector<uint32_t> valid;bool padded=false;for(auto d:actual){if(d==UINT32_MAX){padded=true;continue;}if(padded)throw std::runtime_error("descriptor after padding");valid.push_back(d);}if(valid!=expected)throw std::runtime_error("roster descriptor mismatch");return valid.size();};
    v.valid_big=check(big,eb);v.valid_small=check(small,es);return v;
}
class PrefillRosterSnapshot {
    const char *directory_=nullptr;
    ggml_tensor *op_=nullptr;
    std::shared_ptr<const void> lease_;
    uint64_t epoch_=0;
    int layer_=0,position_=0;
    static constexpr size_t max_export_bytes=size_t(384)<<20;
    template<class T> static std::vector<T> read(ggml_tensor*t,size_t offset,size_t count){
        if(count>SIZE_MAX/sizeof(T)||offset>ggml_nbytes(t)||count*sizeof(T)>ggml_nbytes(t)-offset)throw std::runtime_error("roster read exceeds owner");
        std::vector<T> v(count);ggml_backend_tensor_get(t,v.data(),offset,count*sizeof(T));return v;
    }
    template<class T> static void write(const std::filesystem::path&p,const std::vector<T>&v){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(T)));if(!f)throw std::runtime_error("roster dump write failed");}
public:
    // Disabled path is one getenv branch. No allocation/readback without opt-in.
    void prepare(ggml_tensor *op,size_t members,int layer,int position,uint64_t epoch,const std::shared_ptr<const void>& lease){
        const char *dir=std::getenv("LUCE_DS41_PREFILL_ROSTER_DUMP_DIR");
        if(!dir||!*dir||members!=4||layer!=8||position<2048||!op||op->ne[1]<8000)return;
        static std::atomic<bool> claimed{false};bool expected=false;if(!claimed.compare_exchange_strong(expected,true))return;
        if(!lease||op->op!=GGML_OP_DS41_BULK_FFN)throw std::runtime_error("roster requires active bulk snapshot");
        const size_t input_bytes=size_t(op->ne[0])*size_t(op->ne[1])*2;
        const size_t route_bytes=ggml_nbytes(op->src[1])+ggml_nbytes(op->src[2]);
        if(input_bytes>max_export_bytes/2||route_bytes>max_export_bytes-2*input_bytes)throw std::runtime_error("roster export exceeds384MiB cap");
        directory_=dir;op_=op;lease_=lease;epoch_=epoch;layer_=layer;position_=position;
        // Capture nodes follow bulk execution. Retain these actual owners so
        // gallocr cannot recycle them before post-compute readback.
        for(int s:{1,2,5})ggml_set_output(op_->src[s]);
    }
    // Caller has synchronized the backend and still holds the same snapshot.
    void finish(){
        if(!op_)return;
        const int dim=op_->ne[0],tokens=op_->ne[1],routes=op_->src[1]->ne[0],experts=op_->src[3]->ne[0];
        int inter=0;std::memcpy(&inter,op_->op_params,sizeof(inter));
        const int threshold=ggml_ds41_bulk_big_threshold(op_->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM]);
        const auto w=ggml_ds41_bulk_layout(dim,inter,routes,tokens,experts);
        if(!w.bytes||w.bytes>ggml_nbytes(op_->src[5]))throw std::runtime_error("roster workspace invalid");
        auto ids=read<int32_t>(op_->src[1],0,size_t(tokens)*routes);
        auto routing=read<float>(op_->src[2],0,ids.size());
        auto formats=read<uint8_t>(op_->src[4],0,experts);
        auto pointers=read<uint64_t>(op_->src[3],0,size_t(experts)*6);
        auto bounds=read<int32_t>(op_->src[5],w.bounds,experts+1);
        auto big=read<uint32_t>(op_->src[5],w.desc_big,w.big_tiles);
        auto small=read<uint32_t>(op_->src[5],w.desc_small,w.small_tiles);
        for(float value:routing)if(!std::isfinite(value))throw std::runtime_error("nonfinite routing");
        for(int e=0;e<experts;e++)for(int k=0;k<(formats[e]==4?6:3);k++)if(!pointers[size_t(k)*experts+e])throw std::runtime_error("missing live expert pointer");
        auto validation=validate_prefill_roster(tokens,routes,experts,threshold,ids,formats,bounds,big,small);
        const auto path=std::filesystem::path(directory_)/("layer"+std::to_string(layer_)+"-position"+std::to_string(position_));
        if(!std::filesystem::create_directories(path))throw std::runtime_error("roster output already exists");
        write(path/"ids.i32",ids);write(path/"routing.f32",routing);write(path/"formats.u8",formats);write(path/"pointers.u64",pointers);write(path/"bounds.i32",bounds);write(path/"desc-big.u32",big);write(path/"desc-small.u32",small);
        auto source=read<int32_t>(op_->src[5],w.ids_src,ids.size());
        auto destination=read<int32_t>(op_->src[5],w.ids_dst,ids.size());
        std::vector<bool> seen(ids.size());for(int e=0;e<experts;e++)for(int i=bounds[e];i<bounds[e+1];i++){
            const int d=destination[i];if(d<0||size_t(d)>=ids.size()||seen[d]||ids[d]!=e||source[i]!=d/routes)throw std::runtime_error("roster permutation invalid");seen[d]=true;
        }
        write(path/"ids-src.i32",source);write(path/"ids-dst.i32",destination);
        write(path/"compact-input.bf16",read<uint16_t>(op_->src[5],w.compact_input,size_t(tokens)*dim));
        write(path/"native-input.bf16",read<uint16_t>(op_->src[5],w.native_input,size_t(tokens)*dim));
        std::ofstream f(path/"manifest.json");
        f<<"{\n\"schema\":1,\"diagnostic_only\":true,\"members\":4,\"layer\":"<<layer_<<",\"position\":"<<position_<<",\"epoch\":"<<epoch_<<",\"lease_address\":"<<reinterpret_cast<uintptr_t>(lease_.get())<<",\"lease_held_through_sync_and_dump\":true,\"weights_saved\":false,\"offline_replay_ready\":false,\"addresses_process_local\":true,\"dim\":"<<dim<<",\"tokens\":"<<tokens<<",\"routes\":"<<routes<<",\"experts\":"<<experts<<",\"intermediate\":"<<inter<<",\"threshold\":"<<threshold<<",\"valid_big\":"<<validation.valid_big<<",\"valid_small\":"<<validation.valid_small<<",\"retained_workspace_bytes\":"<<w.bytes<<",\"quant_paths\":{\"16\":\"IQ2_XXS/IQ2_XXS/Q2_K compact BF16 edge\",\"4\":\"native FP4 with native FP8-rounded BF16 input edge\"},\"expert_counts\":[";
        for (int e = 0; e < experts; ++e) {
            f << (e ? "," : "") << validation.counts[e];
        }
        f << "]\n}\n";
        if (!f) throw std::runtime_error("roster manifest write failed");
    }
};
} // namespace luce::common
