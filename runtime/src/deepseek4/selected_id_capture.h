#pragma once
#include "selected_id_capture_plan.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <memory>
#include <array>
#include <cerrno>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Diagnostic only, after the attention graph has finished. Never enabled by
// performance launchers: its explicit fence/file writes invalidate timings.
// One host-backend pinned staging buffer, reused row by row within each dump;
// no pageable numeric fallback. Source tensor remains owned by caller until
// the final fence. The function never retains tensor/context/backend pointers.
static void ds41_capture_final_selection(ggml_backend_t backend,
        const ggml_tensor *carrier,const void *stream_identity,
        int source,int position,int tokens,int ratio,int topk,int candidate_rows,
        uint64_t request_hash) {
    const char *directory=std::getenv("LUCE_DS41_FINAL_SELECTION_CAPTURE_DIR");
    if(!directory || !*directory) return;
    if(!std::getenv("LUCE_DS41_DIAGNOSTIC_UNTIMED"))
        throw std::runtime_error("selection capture requires LUCE_DS41_DIAGNOSTIC_UNTIMED; do not measure this request");
    if(source<0 || source>=40) throw std::runtime_error("selection source outside bounded40-layer profile");
    if(!carrier || carrier->type!=GGML_TYPE_I32 || topk!=512 ||
       carrier->ne[0]<512 || carrier->ne[1]<tokens || carrier->nb[0]!=4)
        throw std::runtime_error("unsupported final-selection carrier");
    for(int frontier : {65536,131072}) {
        const int query_endpoint=luce::deepseek4::selected_id_capture_query_endpoint;
        const int query_end=luce::deepseek4::selected_id_capture_window_end(frontier,query_endpoint);
        // A short request is not a64K/128K observation; only the single
        // intentionally deferred final prompt token may shorten the target.
        if(query_end<frontier-1) continue;
        auto plan=luce::deepseek4::selected_id_capture_plan(position,tokens,query_end);
        if(!plan.rows) continue;
        // Owner-thread diagnostic, at most four distinct stream/cache owners.
        static std::array<const void *,4> streams{};
        auto slot=std::find(streams.begin(),streams.end(),stream_identity);
        if(slot==streams.end()) {
            slot=std::find(streams.begin(),streams.end(),nullptr);
            if(slot==streams.end()) throw std::runtime_error("selection capture exceeds four streams");
            *slot=stream_identity;
        }
        const auto stream_slot=size_t(slot-streams.begin());
        // Fixed two windows/source/stream. O_EXCL-style fopen also prevents
        // accidental overwrites across requests; a failed capture keeps claim.
        const std::string base=std::string(directory)+"/stream-"+std::to_string(stream_slot)+"-source-"+std::to_string(source)+
            "-frontier-"+std::to_string(frontier);
        FILE *claim=std::fopen((base+".claimed").c_str(),"wbx");
        if(!claim) {
            if(errno==EEXIST) continue;
            throw std::runtime_error("selection capture claim failed (directory/permissions/IO)");
        }
        std::fclose(claim);
        auto *device=ggml_backend_get_device(backend);
        auto *host_type=device?ggml_backend_dev_host_buffer_type(device):nullptr;
        using Buffer=std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
        Buffer staging(host_type?ggml_backend_buft_alloc_buffer(host_type,plan.bytes):nullptr,
                       ggml_backend_buffer_free);
        // Native host allocator can fall back to CPU when no provider is bound.
        // Reject that fallback explicitly; diagnostic payload must be pinned.
        if(!staging || ggml_backend_buffer_get_type(staging.get())!=host_type)
            throw std::runtime_error("selection capture pinned admission failed");
        auto *data=static_cast<unsigned char *>(ggml_backend_buffer_get_base(staging.get()));
        if(!data) throw std::runtime_error("selection capture staging unavailable");
        for(int r=0;r<plan.rows;++r)
            ggml_backend_tensor_get_async(backend,carrier,data+size_t(r)*2048,
                size_t(plan.first+r)*carrier->nb[1],2048);
        // Diagnostic fence only. All copies complete before file writes or
        // destruction, and before caller can release/reuse the carrier.
        ggml_backend_synchronize(backend);
        // Scorer causal frontier: (absolute query position + 1)/ratio.
        // These are canonical compressed-row IDs, not raw-token positions.
        if(ratio<=0) throw std::runtime_error("selection capture invalid compression ratio");
        for(int r=0;r<plan.rows;++r) {
            std::array<int32_t,512> sorted{};
            std::memcpy(sorted.data(),data+size_t(r)*2048,2048);
            std::sort(sorted.begin(),sorted.end());
            const int visible=(position+plan.first+r+1)/ratio;
            if(sorted.front()<0 || sorted.back()>=visible ||
               std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())
                throw std::runtime_error("selection capture invalid/duplicate/noncausal selected IDs");
        }
        FILE *out=std::fopen((base+".i32").c_str(),"wbx");
        if(!out) throw std::runtime_error("selection capture output open failed");
        const bool written=std::fwrite(data,1,plan.bytes,out)==plan.bytes;
        const bool closed=std::fclose(out)==0;
        if(!written || !closed) throw std::runtime_error("selection capture output failed");
        FILE *meta=std::fopen((base+".json").c_str(),"wbx");
        if(!meta) throw std::runtime_error("selection capture metadata open failed");
        std::fprintf(meta,"{\"schema\":\"ds41-final-selection-v1\",\"diagnostic_untimed\":true,"
          "\"stream_cache_identity\":\"%p\",\"request_hash\":\"%016llx\",\"source_layer\":%d,\"ratio\":%d,"
          "\"graph_query_position\":%d,\"graph_query_rows\":%d,\"query_first\":%d,"
          "\"query_rows\":512,\"context_frontier\":%d,\"actual_prefill_query_endpoint\":%d,"
          "\"query_end_exclusive\":%d,\"compressed_frontier_at_window_end\":%d,"
          "\"selected_columns\":512,\"candidate_carrier_rows\":%d,\"carrier_ne\":[%lld,%lld],"
          "\"carrier_nb\":[%zu,%zu],\"output_bytes\":%zu,\"raw_window_included\":false}\n",
          stream_identity,(unsigned long long)request_hash,source,ratio,position,tokens,position+plan.first,frontier,query_endpoint,query_end,
          ratio>0?query_end/ratio:0,candidate_rows,(long long)carrier->ne[0],
          (long long)carrier->ne[1],carrier->nb[0],carrier->nb[1],plan.bytes);
        if(std::fclose(meta)!=0) throw std::runtime_error("selection capture metadata failed");
        std::fprintf(stderr,"[selection-capture] UNTIMED source=%d queries=[%d,%d) path=%s\n",
            source,position+plan.first,query_end,base.c_str());
    }
}
