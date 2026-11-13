#include "server/prefix_cache.h"
#include "gguf.h"
#include <cassert>
#include <unistd.h>
using namespace luce::common;
int main() {
    char path[] = "/tmp/ds41-prefix-boundary-XXXXXX";
    const int fd = mkstemp(path); assert(fd >= 0); close(fd);
    auto *metadata = gguf_init_empty();
    const char *words[] = {"a", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"};
    const int32_t types[] = {1, 3, 3, 3, 3};
    gguf_set_arr_str(metadata, "tokenizer.ggml.tokens", words, 5);
    gguf_set_arr_data(metadata, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 5);
    gguf_set_val_u32(metadata, "tokenizer.ggml.eos_token_id", 2);
    assert(gguf_write_to_file(metadata, path, true)); gguf_free(metadata);
    Tokenizer tokenizer; assert(tokenizer.load_from_gguf(path)); unlink(path);
    // Equal token IDs from different execution profiles are different KV.
    {
        PrefixCache domains(8, tokenizer);
        domains.set_prunes_superseded(true);
        std::vector<int32_t> ids(1024,0);
        ids[0]=1; ids[1]=3; ids.back()=4;
        const ServingProfile profiles[]{ServingProfile::full,ServingProfile::fast_1bit,
                                        ServingProfile::fast_2bit};
        int saved[3]{};
        for (int i=0;i<3;++i) {
            assert(domains.lookup(ids,profiles[i]).first==-1);
            auto capture=domains.reserve_inline_snap(ids,0,false,1024,-1,{},6,0,profiles[i]);
            assert(capture.active());
            saved[i]=capture.slot();
            auto moved=std::move(capture);
            assert(moved.commit(ids,1024));
            for(int j=0;j<=i;++j)
                assert(domains.lookup(ids,profiles[j])==std::make_pair(saved[j],1024));
        }
        assert(hash_prefix(ids.data(),1024)==hash_prefix(ids.data(),1024,ServingProfile::full));
        assert(hash_prefix(ids.data(),1024,profiles[0])!=hash_prefix(ids.data(),1024,profiles[1]));
        assert(hash_prefix(ids.data(),1024,profiles[1])!=hash_prefix(ids.data(),1024,profiles[2]));
        auto longer=ids; longer.resize(1200,0); longer.back()=4;
        auto next=domains.reserve_inline_snap(longer,1024,false,1200,saved[1],{},6,0,profiles[1]);
        assert(next.active());
        const int newer_slot=next.slot();
        assert(next.commit(longer,1200));
        domains.prune_superseded_ancestors(newer_slot);
        assert(domains.lookup(ids,profiles[0]).first==saved[0]);
        assert(domains.lookup(ids,profiles[2]).first==saved[2]);
        auto entries=domains.entries_for_shutdown();
        assert(entries.size()>=3);
        bool found[3]{};
        for(const auto &entry:entries) found[unsigned(entry.profile)]=true;
        assert(found[0]&&found[1]&&found[2]);
    }
    const int32_t legacy_ids[]{1,2,3,4,5,6,7,8};
    const PrefixHash legacy_hash{0x65,0x83,0x20,0xea,0xb3,0x2f,0x93,0xd8,0xee,0x0a,0xe3,0xdf,0x7b,0x96,0xc3,0x03};
    assert(hash_prefix(legacy_ids,8)==legacy_hash);
    PrefixCache cache(2, tokenizer);
    assert(!cache.disabled());
    std::vector<int32_t> prompt(1024, 0);
    prompt[0] = 1; prompt[1] = 3; prompt.back() = 4;
    assert((find_all_boundaries(prompt, cache.chat_markers()) == std::vector<int>{2,1024}));
    {
        auto old = cache.reserve_inline_snap(prompt);
        assert(old.active() && old.target_cut() == 2);
    }
    auto capture = cache.reserve_inline_snap(prompt, 0, false, 0, -1,
        [](int){return size_t(1024);}, 6);
    assert(capture.active() && capture.target_cut() == 1024);
    const int slot = capture.slot();
    capture.commit(prompt, 1024);
    assert(cache.lookup(prompt) == std::make_pair(slot, 1024));
    // Forced/shared tiny head must also yield to the reachable terminal boundary.
    PrefixCache forced_cache(2, tokenizer);
    auto forced = forced_cache.reserve_inline_snap(prompt, 0, true, 2, -1, {}, 6);
    assert(forced.active() && forced.target_cut() == 1024);
    // Four independent conversations hold initial captures concurrently, then
    // save completion descendants. Logical snapshot bytes can greatly exceed
    // newly owned bytes when all retained views share an admitted KV pool.
    auto retained_conversations = [&](size_t budget) {
        constexpr size_t checkpoint_bytes = 1285403136;
        PrefixCache concurrent(8, tokenizer);
        concurrent.set_max_resident_bytes(budget);
        concurrent.set_prunes_superseded(true);
        std::vector<std::vector<int32_t>> prompts;
        std::vector<PrefixCache::InlineReservation> pending;
        for (int i = 0; i < 4; ++i) {
            auto tokens = prompt;
            tokens[2] = 100 + i;
            prompts.push_back(tokens);
            pending.push_back(concurrent.reserve_inline_snap(tokens, 0, false, 0, -1,
                [](int) { return checkpoint_bytes; }, 6));
            assert(pending.back().active());
        }
        for (int i = 0; i < 4; ++i) {
            assert(pending[i].commit(prompts[i], checkpoint_bytes));
            auto delivered = prompts[i];
            delivered.resize(delivered.size() + 128, 0);
            auto end = concurrent.reserve_inline_snap(delivered, 0, false,
                int(delivered.size()), -1, [](int) { return checkpoint_bytes; }, 6);
            if (end.active()) {
                const int destination = end.slot();
                assert(end.commit(delivered, checkpoint_bytes));
                concurrent.prune_superseded_ancestors(destination);
            }
            concurrent.take_evicted();
        }
        int hits = 0;
        for (auto tokens : prompts) {
            tokens.resize(tokens.size() + 160, 0);
            hits += concurrent.lookup(tokens).second >= 1024;
        }
        return hits;
    };
    const int constrained = retained_conversations(size_t(6671) << 20);
    const int admitted_views = retained_conversations(size_t(1285403136) * 9);
    std::fprintf(stderr, "Four-stream prefix retention: capped=%d/4 admitted_views=%d/4\n",
                 constrained, admitted_views);
    assert(constrained < 4 && admitted_views == 4);

    // Capacity reclamation must return the real key for asynchronous spill,
    // preserve an active restore source and leave capture credits untouched.
    {
        PrefixCache pressure(3,tokenizer);
        for(int slot=0;slot<3;++slot) {
            auto tokens=prompt;tokens[2]=100+slot;
            pressure.confirm_inline_snap(slot,int(tokens.size()),tokens,slot==0,1024);
        }
        auto incoming=prompt;incoming[2]=200;
        auto held=pressure.reserve_inline_snap(incoming,0,false,0,0,
            [](int){return size_t(1024);},6);
        assert(held.active());
        const int reserved=held.slot();
        PrefixCache::Evicted victim;
        assert(pressure.reclaim_oldest(victim,0));
        assert(victim.slot!=0&&victim.slot!=reserved&&victim.ids[2]==100+victim.slot&&victim.persist);
        assert(!pressure.reclaim_oldest(victim,0));
        held.cancel();
        assert(pressure.reclaim_oldest(victim,0)&&victim.slot==reserved);
        assert(!pressure.reclaim_oldest(victim,0));
        assert(pressure.reclaim_oldest(victim)&&victim.slot==0); // Cold protected heads can spill too.
        assert(pressure.stats().in_use==0);
    }

    // Eight-hour RAM expiry uses a fake monotonic clock: no sleeps, and
    // candidate probes must not silently refresh an unused checkpoint.
    {
        auto now=std::chrono::steady_clock::time_point{}+std::chrono::hours(100);
        PrefixCache timed(1,tokenizer);
        timed.set_inline_clock([&]{return now;});
        timed.set_inline_ttl_seconds(8*3600);
        timed.confirm_inline_snap(0,int(prompt.size()),prompt,true,1024);
        now+=std::chrono::hours(7);
        assert(timed.lookup_candidate(prompt,int(prompt.size())).first==0);
        now+=std::chrono::hours(1);
        assert(timed.lookup_candidate(prompt,int(prompt.size())).first==-1);
        PrefixCache::Evicted expired;
        assert(timed.reclaim_expired(expired)&&expired.slot==0&&!expired.persist);
        assert(timed.stats().in_use==0);

        timed.confirm_inline_snap(0,int(prompt.size()),prompt,false,1024);
        now+=std::chrono::hours(7);
        assert(timed.lookup(prompt).first==0); // An actual restore refreshes TTL.
        now+=std::chrono::hours(7);
        assert(!timed.reclaim_expired(expired));
        auto incoming=prompt;incoming[2]=200;
        auto held=timed.reserve_inline_snap(incoming,0,false,0,-1,
            [](int){return size_t(1024);},6);
        assert(held.active());
        now+=std::chrono::hours(2);
        assert(held.slot()==0);
        assert(!timed.reclaim_expired(expired)); // The expired incumbent is reserved.
        held.cancel();
        assert(timed.reclaim_expired(expired)&&expired.slot==0);
        timed.set_inline_ttl_seconds(0);
        timed.confirm_inline_snap(0,int(prompt.size()),incoming,false,1024);
        now+=std::chrono::hours(24*365);
        assert(!timed.reclaim_expired(expired));
        assert(timed.lookup_candidate(incoming,int(incoming.size())).first==0);
    }


}
