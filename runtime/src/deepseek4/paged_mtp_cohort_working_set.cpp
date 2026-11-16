#include "verifier_sizing_pages.h"
#include "paged_mtp_cohort_working_set.h"
#include "ggml-cuda/eager-replay-limits.h"
#include "prepared_model_descriptors.h"
#include "deepseek4_internal.h"
#include "deepseek4_paged_prefix.h"
#include "paged_mtp_cohort_graph_inputs.h"
#include "paged_mtp_target_memory.h"
#include "paged_engram_worker.h"
#include "mtp_kernel_scratch_accumulator.h"
#include "startup_workspace_plan.h"
#include "common/numeric_upload_layout.h"
#include <algorithm>
#include <array>
#include <functional>
#include <set>
#include <stdexcept>
#include <chrono>
#include <cstdio>
namespace luce::common {
PagedMtpCohortWorkingSet size_paged_mtp_cohort_working_set(
        PreparedModelDescriptors &descriptors, ggml_backend_buffer_type_t buft,
        uint32_t minimum_context, uint32_t maximum_context) {
    PagedMtpCohortWorkingSet result;
    const auto started=std::chrono::steady_clock::now();
    try {
#if !defined(__GLIBCXX__) || !defined(__GLIBC__) || _GLIBCXX_RELEASE != 16 || __GLIBC__ != 2 || __GLIBC_MINOR__ != 44
        throw std::invalid_argument("cohort host capacity requires qualified libstdc++16/glibc2.44");
#endif
        const auto &w=descriptors.weights();auto &cache=descriptors.cache();
        const auto &base=descriptors.verification_inputs();
        if(!buft || cache.plan.slots!=4 || cache.plan.max_ctx!=401408 ||
            !base.backend_capabilities || !base.backend_capabilities->hip_backend || !base.adaptive ||
            !w.hc_staggered_pre || !w.shared_index_topk || w.fused_verify_f16_kv ||
            minimum_context!=131072 || maximum_context!=139264 ||
            !w.n_indexer_top_k || w.n_indexer_top_k>1024)
            throw std::invalid_argument("unsupported steady-history cohort profile");
        // Beyond these thresholds, position changes only the independent
        // compressor phase and monotone history extents. Page boundaries only
        // change map values; all maps retain full per-sequence page capacity.
        for(auto ratio:w.compress_ratios) {
            if(ratio>2)throw std::invalid_argument("cohort supports compressor ratios0/1/2");
            const uint64_t threshold=std::max<uint64_t>(2u*w.n_indexer_top_k,
                uint64_t(std::max(w.candidate_topk_blocks,0))*uint64_t(std::max(w.candidate_block_size,0)));
            if(ratio && uint64_t(minimum_context)<threshold*ratio+128)
                throw std::invalid_argument("cohort history band crosses indexer topology threshold");
        }
        using luce::deepseek4::workspace_add;using luce::deepseek4::workspace_mul;
        const auto add=[](size_t a,size_t b){return size_t(workspace_add(a,b));};
        const auto mul=[](size_t a,size_t b){return size_t(workspace_mul(a,b));};
        const auto page=[](size_t n){return size_t(luce::deepseek4::workspace_align(n,4096));};
        NumericUploadLayout upload;size_t max_nodes=0;
        std::array<PagedMtpCohortSlot,4> sequences{};
        const size_t layers=size_t(w.n_layer),state_bytes=deepseek4_paged_prefix_state_bytes(cache);
        const size_t journal_layer=add(mul(16,w.n_expert),sizeof(ds41_sample_tail));
        std::function<void(size_t,size_t)> enumerate=[&](size_t member,size_t count) {
            if(member<count) {
                for(uint32_t width=1;width<=3;++width)for(uint32_t parity=0;parity<2;++parity) {
                    uint64_t start=maximum_context-width;
                    if((start&1)!=parity)--start;
                    sequences[member]={int(member),1,member+1,start,width};
                    enumerate(member+1,count);
                }
                return;
            }
            DeepSeek4PagedCohortGraphInputs cohort;
            cohort.snapshots.manifest=PagedMtpCohortRows::make(sequences.data(),count,cache.plan.max_ctx);
            const auto &manifest=cohort.snapshots.manifest;const size_t q=manifest.rows;
            cohort.journal_layer_bytes=journal_layer;cohort.journal_bytes=mul(mul(layers,q),journal_layer);
            for(size_t slot=0;slot<count;++slot) {
                auto &snap=cohort.snapshots.slot_snapshots[slot];
                snap.state_bytes=state_bytes;snap.stride=paged_mtp_snapshot_align(state_bytes);
                snap.prefixes=sequences[slot].width-1;snap.bytes=mul(snap.stride,snap.prefixes);
            }
            std::vector<int32_t> slots(q),tables(mul(q,cache.plan.max_blocks_per_sequence));
            std::vector<int64_t> positions(q);
            for(size_t row=0;row<q;++row) {
                slots[row]=manifest.row_slots[row];positions[row]=manifest.identities[row].position;
                for(uint32_t block=0;block<cache.plan.max_blocks_per_sequence;++block)
                    tables[row*cache.plan.max_blocks_per_sequence+block]=verifier_sizing_page_id(block,slots[row],
                        cache.plan.max_blocks_per_sequence,cache.plan.physical_blocks);
            }
            std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(layers);
            for(size_t layer=0;layer<layers;++layer)
                if(!prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),q,tables.data(),
                        cache.plan.max_blocks_per_sequence,cache.plan.physical_blocks,w.compress_ratios[layer],rows[layer]))
                    throw std::runtime_error("cohort sizing row preparation failed");
            auto inputs=base;inputs.bucket_history=false;inputs.cohort=&cohort;
            // Prove both supported map policies even when the optimized one is
            // currently selected; no environment toggle can evade this bound.
            for(bool buckets:{false,true}) {
                inputs.mapped_buckets=buckets;
                const auto estimate=deepseek4_size_paged_verification(w,cache,rows,buft,inputs);
                // This qualified cohort family is intended for eager replay.
                // Check every topology during the existing envelope, before
                // granting row admission. Ordinary full-capacity AR is separate.
                if(!ggml_cuda_eager_topology_nodes_supported(estimate.graph_nodes))
                    throw std::runtime_error("cohort exceeds bounded replay topology nodes");
                if(!estimate.kernel_scratch.complete)
                    throw std::runtime_error("cohort kernel scratch: "+estimate.kernel_scratch.reason);
                merge_mtp_evaluation_scratch(result.kernel_scratch,estimate.kernel_scratch,"cohort");
                ++result.topology_families;
                if(result.topology_families%128==0) {
                    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
                    std::fprintf(stderr,"[ds41-cohort-sizing-progress] families=%zu expected=3108 elapsed_s=%.3f\n",
                        result.topology_families,elapsed);
                    if(elapsed>900)throw std::runtime_error("cohort sizing exceeded fifteen-minute CPU budget");
                }
                result.graph_temporaries=std::max(result.graph_temporaries,estimate.all_temporaries_bytes);
                result.metadata=std::max(result.metadata,estimate.metadata_bytes);
                max_nodes=std::max(max_nodes,estimate.graph_nodes);
                upload.keys=std::max(upload.keys,estimate.upload_keys);upload.i32=std::max(upload.i32,estimate.upload_i32);
                upload.i64=std::max(upload.i64,estimate.upload_i64);upload.gather=std::max(upload.gather,estimate.upload_gather);
            }
        };
        for(size_t count=1;count<=4;++count)enumerate(0,count);
        if(result.topology_families!=3108)
            throw std::logic_error("incomplete cohort width/phase/policy enumeration");
        size_t layer_history=0,ratio_history=0;std::set<uint32_t> ratios;
        for(auto ratio:w.compress_ratios) {
            const size_t history=ratio?(maximum_context-1)/ratio:0;
            const size_t capacity=ratio?std::min(size_t(cache.plan.physical_blocks)*(128/ratio),
                ((size_t(maximum_context)/ratio+255)/256)*256):0;
            layer_history=add(layer_history,add(127,std::max(history,capacity)));ratios.insert(ratio);
        }
        for(auto ratio:ratios)ratio_history=add(ratio_history,add(127,ratio?(maximum_context-1)/ratio:0));
        result.local_history_capacity=mul(8*12,add(mul(2,layer_history),ratio_history));
        result.graph_temporaries=add(result.graph_temporaries,mul(2*sizeof(int32_t)*12,mul(layers,w.n_indexer_top_k)));
        upload.gather=luce::deepseek4::workspace_align(upload.gather,262144);
        // The actual worker uses its existing five-token reader. A cohort
        // performs independent chronological one-row reads across slots; a
        // same-slot whole read has at most three rows.
        upload.reader_bytes=upload.keys?DeepSeek4EngramReadScratch::required_bytes(5,2,24):0;
        result.upload=page(upload.bytes());result.upload_replacement_overlap=result.upload;
        // Charge the optional early seed even when disabled: the runtime can
        // retain this independent owner while a complete cohort reader exists.
        if(upload.keys) {NumericUploadLayout seed;seed.keys=2*6*24*256;
            seed.reader_bytes=DeepSeek4EngramReadScratch::required_bytes(5,2,24);
            result.mandatory_bytes=page(seed.bytes());}
        const size_t controls=add(mul(2,max_nodes),add(mul(16*12,layers),128));
        result.control_capacity=add(mul(controls,64),mul(12,cache.plan.physical_blocks));
        result.malloc_allocation_count=controls;result.malloc_rounding=mul(4096,controls);
        for(auto bytes:{result.graph_temporaries,result.metadata,result.upload,result.upload_replacement_overlap,
            result.local_history_capacity,result.control_capacity,result.malloc_rounding,result.kernel_scratch.total_charge})
            result.mandatory_bytes=add(result.mandatory_bytes,page(bytes));
        result.minimum_context=minimum_context;result.maximum_context=maximum_context;result.maximum_rows=12;
        result.supported=true;
    } catch(const std::exception &e) {result.reason=e.what();result.mandatory_bytes=0;}
    std::fprintf(stderr,"[ds41-cohort-sizing] complete=%d families=%zu elapsed_s=%.3f mandatory=%zu reason=%s\n",
        result.supported,result.topology_families,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count(),
        result.mandatory_bytes,result.reason.c_str());
    return result;
}
}
