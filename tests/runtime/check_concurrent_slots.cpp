// Exercise the actual serving allocator and slot manager without model weights.
// Physical KV markers stand in for device rows; ownership, append/rollback,
// retained-prefix restoration and slot-generation behavior are production code.
#include "common/concurrency/seq_slot_manager.h"
#include "server/admission_retry_queue.h"
#include "deepseek4/adaptive_paged_activity.h"
#include "deepseek4/adaptive_paged_policy.h"
#include "deepseek4/paged_workspace_admission.h"
#include <algorithm>
#include <cassert>
#include <map>
#include <vector>
using namespace luce::common;
int main() {
    { // Admission covers the first step without a second whole-pool growth.
        using luce::deepseek4::paged_writer_capacity;
        PagedKvPool pool(1028,4,128);
        PagedKvSequenceHandle owner;
        const auto admitted=paged_writer_capacity(0,513,1);
        assert(admitted==515); // Old admission asked 514; first step asked 515.
        assert(pool.acquire_reserved(1,65536+128,owner)==PagedKvStatus::Ok);
        assert(pool.append(owner,65535).status==PagedKvStatus::Ok);
        const auto used=pool.physical_block_count()-pool.free_block_count();
        assert(paged_writer_capacity(used,0,1)==admitted);
        assert(paged_writer_capacity(used,0,4)==used+8);
    }

    { // Shared immutable prefixes never make writers share a mutable tail.
        PagedKvPool pool(32,5,128);
        PagedKvSequenceHandle source;
        assert(pool.acquire_reserved(1,256,source)==PagedKvStatus::Ok);
        assert(pool.append(source,127));
        PagedKvPrefix prefix;PagedKvPrefixCopy snapshot;
        assert(pool.retain_prefix(source,127,prefix,snapshot)==PagedKvStatus::Ok);
        std::vector<uint32_t> tails;
        for(unsigned i=0;i<4;++i) {
            PagedKvSequenceHandle writer;PagedKvPrefixCopy copy;
            assert(pool.acquire_reserved(i+2,256,writer)==PagedKvStatus::Ok);
            assert(pool.restore_prefix(writer,prefix,copy,true)==PagedKvStatus::Ok);
            assert(copy.required() && copy.destination!=snapshot.destination);
            assert(std::find(tails.begin(),tails.end(),copy.destination)==tails.end());
            tails.push_back(copy.destination);
            assert(pool.append(writer,2));
        }
        // Preserve two emergency pages per writer even with private tails.
        const auto used=pool.physical_block_count()-pool.free_block_count();
        assert(luce::deepseek4::paged_writer_capacity(used,0,4)==used+8);
    }
    { // A slow resource admission cannot monopolize other ready requests.
        AdmissionRetryQueue<int> queue;int long_request=1,short_request=2,later=3;
        const auto now=AdmissionRetryQueue<int>::Clock::now();
        queue.defer(&long_request,now+std::chrono::seconds(1));
        queue.defer(&short_request,now);
        assert(queue.pop_ready(now)==&short_request);
        assert(queue.pop_ready(now)==nullptr);
        queue.defer(&later,now);
        assert(queue.pop_ready(now)==&later);
        bool duplicate=false;
        try {queue.defer(&long_request,now);}catch(const std::logic_error &){duplicate=true;}
        assert(duplicate && queue.size()==1);
        queue.resources_changed();assert(queue.pop_ready(now)==&long_request);
        assert(queue.empty());
        queue.defer(&long_request,now);queue.defer(&short_request,now);
        assert(queue.pop_ready(now)==&long_request);
        queue.defer(&long_request,now);
        assert(queue.pop_ready(now)==&short_request); // fair retry rotation
        int finished=0;queue.drain([&](int *job){assert(job==&long_request);++finished;});
        assert(finished==1 && queue.empty());
    }
    { // Slot reuse cannot inherit a retired request's compact execution policy.
        PagedKvPool pool(16, 2, 2);
        SeqSlotManager slots(pool, 32);
        SamplerCfg sampler;
        auto fast = slots.admit(1, {1,2,3}, sampler, nullptr, nullptr,
                                ServingProfile::fast_1bit);
        auto full = slots.admit(2, {4,5,6}, sampler);
        assert(fast.status == SeqEngine::AdmitResult::Status::admitted);
        assert(full.status == SeqEngine::AdmitResult::Status::admitted);
        assert(slots.slot(fast.slot).serving_profile == ServingProfile::fast_1bit);
        assert(slots.slot(full.slot).serving_profile == ServingProfile::full);
        slots.retire(fast.slot);
        auto reused = slots.admit(3, {7,8,9}, sampler);
        assert(reused.status == SeqEngine::AdmitResult::Status::admitted);
        assert(reused.slot == fast.slot);
        assert(slots.slot(reused.slot).serving_profile == ServingProfile::full);
        slots.retire(reused.slot);
        auto fast2 = slots.admit(4, {1,2}, sampler, nullptr, nullptr,
                                 ServingProfile::fast_2bit);
        assert(fast2.status == SeqEngine::AdmitResult::Status::admitted);
        assert(slots.slot(fast2.slot).serving_profile == ServingProfile::fast_2bit);
        slots.retire(fast2.slot);
        slots.retire(full.slot);
    }
    assert(ds41_adaptive_context_supported(401408));
    assert(ds41_adaptive_context_supported(524288));
    assert(!ds41_adaptive_context_supported(0));
    assert(!ds41_adaptive_context_supported(524289));
    { // The real scheduler boundary rejects over-budget or misleading bursts.
        SeqEngine::StepPlan plan;
        plan.decode.push_back({0, 7, true, 3});
        SeqEngine::StepResult result;
        SeqEngine::DecodeOutput output;
        output.slot = 0; output.token = 9; output.committed_tokens = {8};
        output.spec_accepted = 1; output.spec_proposed = 2;
        result.decode.push_back(output);
        assert(validate_step_result(plan, result, 1).empty());
        result.decode[0].committed_tokens.clear();
        assert(!validate_step_result(plan, result, 1).empty());
        result.decode[0].committed_tokens = {8};
        plan.decode[0].max_new_tokens = 1;
        assert(!validate_step_result(plan, result, 1).empty());
        plan.decode[0].max_new_tokens = 3;
        plan.decode[0].allow_speculation = false;
        assert(!validate_step_result(plan, result, 1).empty());
        result.decode[0].committed_tokens.clear();
        result.decode[0].spec_accepted = result.decode[0].spec_proposed = 0;
        assert(validate_step_result(plan, result, 1).empty());
    }

    { // Deferral preserves the pending decode while another slot prefills.
        SeqEngine::StepPlan plan;
        plan.decode.push_back({0,7,true,3});
        plan.prefills.push_back({1,8});
        SeqEngine::StepResult result;
        SeqEngine::DecodeOutput output;
        output.slot=0;output.deferred=true;
        result.decode.push_back(output);
        SeqEngine::PrefillOutput progress;
        progress.slot=1;
        result.prefills.push_back(progress);
        assert(validate_step_result(plan,result,2).empty());
        int advances=0;
        assert(!consume_decode_output_tokens(output,[&](int32_t){++advances;return true;}));
        assert(advances==0);
        const auto clean=output;
        auto rejects=[&](auto mutate) {
            result.decode[0]=clean;mutate(result.decode[0]);
            assert(!validate_step_result(plan,result,2).empty());
        };
        rejects([](auto &o){o.token=9;});
        rejects([](auto &o){o.failed=true;});
        rejects([](auto &o){o.error="unexpected";});
        rejects([](auto &o){o.committed_tokens={8};});
        rejects([](auto &o){o.spec_accepted=1;});
        rejects([](auto &o){o.spec_proposed=1;});
        result.decode[0]=clean;plan.prefills.clear();result.prefills.clear();
        assert(!validate_step_result(plan,result,2).empty());
        result.awaiting_owned_work=true;
        assert(validate_step_result(plan,result,2).empty());
        result.awaiting_owned_work=false;
        plan.decode.push_back({1,8,true,3});
        SeqEngine::DecodeOutput peer;peer.slot=1;peer.token=9;
        result.decode.push_back(peer);
        assert(validate_step_result(plan,result,2).empty());
        result.decode[1].deferred=true;result.decode[1].token=-1;
        assert(!validate_step_result(plan,result,2).empty());
        result.awaiting_owned_work=true;
        result.error="failed";result.decode.clear();
        assert(!validate_step_result(plan,result,2).empty());
    }

    { // Resource waits are explicit, immutable and separately paced.
        SeqEngine::StepPlan plan;
        plan.decode.push_back({0,7,true,3});
        SeqEngine::StepResult result;
        SeqEngine::DecodeOutput output; output.slot=0;output.deferred=true;
        result.decode.push_back(output);
        for(auto reason:{SeqEngine::ResourceWait::workspace_sizing,
                         SeqEngine::ResourceWait::owner_release,
                         SeqEngine::ResourceWait::memory_capacity}) {
            result.resource_wait=reason;
            assert(validate_step_result(plan,result,2).empty());
            assert(step_resource_wait_milliseconds(reason)>0);
        }
        assert(step_resource_wait_milliseconds(SeqEngine::ResourceWait::memory_capacity)==100);
        assert(step_resource_wait_milliseconds(SeqEngine::ResourceWait::none)==0);
        result.decode[0].deferred=false;result.decode[0].token=9;
        assert(!validate_step_result(plan,result,2).empty());
        result.decode[0]=output;
        plan.prefills.push_back({1,8});
        SeqEngine::PrefillOutput prefill;prefill.slot=1;
        result.prefills.push_back(prefill);
        assert(validate_step_result(plan,result,2).empty());
        result.prefills[0].tokens_advanced=1;
        assert(!validate_step_result(plan,result,2).empty());
        result.resource_wait=SeqEngine::ResourceWait::none;
        assert(validate_step_result(plan,result,2).empty());
        result.prefills[0].tokens_advanced=-1;
        assert(!validate_step_result(plan,result,2).empty());
    }

    assert(ds41_paged_prefill_allowed(PrefillAttentionMode::Dense,true));
    assert(!ds41_paged_prefill_allowed(PrefillAttentionMode::Dense,false));
    assert(ds41_paged_prefill_allowed(PrefillAttentionMode::Exact,false));
    assert(ds41_paged_prefill_allowed(PrefillAttentionMode::Sparse,false));
    { // Full requested address geometry, without GPU payload or model work.
        constexpr int context = 401408, prompt_tokens = 400000, streams = 4;
        constexpr int blocks = (context + 127) / 128;
        PagedKvPool long_pool(streams * blocks, streams, 128);
        SeqSlotManager long_slots(long_pool, context);
        SamplerCfg greedy;
        greedy.temp = 0;
        std::vector<unsigned char> owned(streams * blocks * 128, 0);
        std::vector<int> active;
        for (int i = 0; i < streams; ++i) {
            auto admitted = long_slots.admit(1000 + i, std::vector<int32_t>(prompt_tokens, i), greedy);
            assert(admitted.status == SeqEngine::AdmitResult::Status::admitted);
            active.push_back(admitted.slot);
            const auto appended = long_slots.append_prefill(admitted.slot, prompt_tokens);
            assert(appended.ok && appended.rows.size() == prompt_tokens);
            for (auto row : appended.rows) {
                assert(row >= 0 && size_t(row) < owned.size() && !owned[size_t(row)]);
                owned[size_t(row)] = 1;
            }
            long_slots.commit_prefill(admitted.slot);
        }
        assert(long_slots.admit(2000, {1}, greedy).status == SeqEngine::AdmitResult::Status::busy);
        for (int slot : active) {
            const auto token = long_slots.append_token(slot, 7);
            assert(token.ok && token.position == prompt_tokens);
            long_slots.commit_step(slot);
            assert(long_slots.slot(slot).cur_pos == prompt_tokens + 1);
        }
        for (int slot : active) long_slots.retire(slot);
    }
    PagedKvPool pool(32,2,4);
    SeqSlotManager slots(pool,64);
    SamplerCfg sampler;
    sampler.temp=0;
    auto a=slots.admit(101,{11,12,13,14,15},sampler);
    auto b=slots.admit(202,{21,22,23,24,25},sampler);
    assert(a.status==SeqEngine::AdmitResult::Status::admitted);
    assert(b.status==SeqEngine::AdmitResult::Status::admitted && a.slot!=b.slot);
    auto old_handle=slots.slot(a.slot).handle;
    auto busy=slots.admit(303,{31},sampler);
    assert(busy.status==SeqEngine::AdmitResult::Status::busy);
    std::map<int64_t,int> kv;
    auto fill=[&](int slot,int tag) {
        auto p=slots.append_prefill(slot,5);
        assert(p.ok&&p.rows.size()==5);
        for(size_t i=0;i<p.rows.size();++i) {
            assert(!kv.count(p.rows[i]));
            kv[p.rows[i]]=tag+int(i);
        }
        slots.commit_prefill(slot);
        return p.rows;
    };
    auto rows_a=fill(a.slot,100),rows_b=fill(b.slot,200);
    { // Readiness reservation skips a blocked decoder without weakening the
      // original complete-cohort contract or changing its canonical state.
        const auto position=slots.slot(a.slot).cur_pos;
        const auto history=slots.slot(a.slot).sample_history;
        const auto rng=slots.slot(a.slot).rng;
        uint32_t owned_before=0,owned_after=0;
        assert(pool.owned_block_count(slots.slot(a.slot).handle,owned_before)==PagedKvStatus::Ok);
        assert(!slots.reserve_decode({0,1}));
        assert(slots.reserve_selected_decode({0,1}));
        assert(slots.reserve_selected_decode({0,0}));
        assert(!slots.reserve_selected_decode({-1,1}));
        assert(pool.owned_block_count(slots.slot(a.slot).handle,owned_after)==PagedKvStatus::Ok);
        assert(owned_before==owned_after && slots.slot(a.slot).cur_pos==position);
        assert(slots.slot(a.slot).sample_history==history && slots.slot(a.slot).rng==rng);
        auto staged=slots.append_token(a.slot,42);assert(staged.ok);
        assert(!slots.reserve_selected_decode({0,1}));
        assert(slots.rollback_step(a.slot));
    }
    for(int turn=0;turn<3;++turn) {
        assert(slots.reserve_decode({1,1}));
        for(int slot:{a.slot,b.slot}) {
            auto p=slots.append_token(slot,40+turn);
            assert(p.ok&&p.position==5+turn&&!kv.count(p.physical_row));
            kv[p.physical_row]=slot*1000+turn;
            slots.commit_step(slot);
        }
        assert(slots.decoding_count()==2);
        for(int i=0;i<5;++i) {
            assert(kv.at(rows_a[i])==100+i);
            assert(kv.at(rows_b[i])==200+i);
        }
    }
    // A failed target step rolls back positions/history and can be retried.
    auto failed=slots.append_token(a.slot,99);
    assert(failed.ok && slots.rollback_step(a.slot));
    assert(slots.slot(a.slot).cur_pos==8);
    auto retry=slots.append_token(a.slot,100);
    assert(retry.ok&&retry.position==8);
    slots.commit_step(a.slot);
    // Capture only consumed rows, then retire. A new request restores that
    // prefix into its own pages; the other live stream remains untouched.
    std::vector<int> retained;
    for(auto row:rows_a)retained.push_back(kv.at(row));
    slots.retire(a.slot);
    auto c=slots.admit(303,{11,12,13,14,15,16},sampler);
    assert(c.status==SeqEngine::AdmitResult::Status::admitted);
    assert(slots.slot(c.slot).handle.generation!=old_handle.generation);
    PagedKvSequenceSnapshot stale;
    assert(pool.sequence(old_handle,stale)==PagedKvStatus::StaleHandle);
    auto restored=slots.seed_restored_prefix(c.slot,5);
    assert(restored.ok&&restored.rows.size()==5);
    for(int i=0;i<5;++i)kv[restored.rows[i]]=retained[i];
    auto suffix=slots.append_prefill(c.slot,1);
    assert(suffix.ok&&suffix.rows.size()==1);
    slots.commit_prefill(c.slot);
    assert(slots.slot(c.slot).cur_pos==6);
    for(int i=0;i<5;++i)assert(kv.at(rows_b[i])==200+i);
    slots.retire(c.slot);slots.retire(b.slot);
    assert(pool.active_sequence_count()==0&&pool.free_block_count()==32);
    // Cohort exclusion lasts through the final GPU fence, independent of
    // individual request identities or which expert formats were selected.
    AdaptivePagedActivity activity;
    int acquired=0,released=0,fences=0;
    auto acquire=[&]{++acquired;return std::shared_ptr<void>(&acquired,[&](void*){++released;});};
    activity.ensure(acquire);activity.ensure(acquire);
    activity.release_if_idle(true,[&]{++fences;});
    assert(acquired==1&&released==0);
    activity.release_if_idle(false,[&]{assert(!released);++fences;});
    assert(fences==1&&released==1);
    auto limits=ds41_adaptive_paged_limits(2,2);
    assert(limits.max_prefill_sequences==0);
    // Prefix-aware admission reserves only the suffix, allowing two continued
    // streams to share a long prefix without reserving two cold copies first.
    {
        PagedKvPool shared_pool(12,2,4);
        SeqSlotManager shared_slots(shared_pool,32);
        std::vector<int32_t> original(20,7),continued(24,7);
        auto source=shared_slots.admit(1,original,sampler);
        assert(source.status==SeqEngine::AdmitResult::Status::admitted);
        assert(shared_slots.append_prefill(source.slot,20).ok);
        shared_slots.commit_prefill(source.slot);
        PagedKvPrefix prefix;PagedKvPrefixCopy capture;
        assert(shared_pool.retain_prefix(shared_slots.slot(source.slot).handle,20,prefix,capture)==PagedKvStatus::Ok);
        shared_slots.retire(source.slot);
        PagedKvPrefixCopy first_copy,second_copy;
        auto first=shared_slots.admit(2,continued,sampler,&prefix,&first_copy);
        auto second=shared_slots.admit(3,continued,sampler,&prefix,&second_copy);
        assert(first.status==SeqEngine::AdmitResult::Status::admitted);
        assert(second.status==SeqEngine::AdmitResult::Status::admitted);
        assert(!first_copy.required()&&!second_copy.required()&&shared_pool.free_block_count()==3);
        for(int slot:{first.slot,second.slot}){
            assert(shared_slots.slot(slot).cur_pos==20);
            auto suffix=shared_slots.append_prefill(slot,4);assert(suffix.ok);
            shared_slots.commit_prefill(slot);
        }
        prefix.reset();shared_slots.retire(first.slot);shared_slots.retire(second.slot);
        assert(shared_pool.free_block_count()==12);
    }
}
