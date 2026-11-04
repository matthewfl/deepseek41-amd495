#include "deepseek4/deepseek4_paged_mtp_cohort.h"
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_paged_mtp.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "common/concurrency/seq_slot_manager.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstring>
#include <cstdio>
using namespace luce::common;
namespace {
PagedMtpCohortArena arena(size_t bytes) {
    auto owner = std::make_shared<std::vector<uint64_t>>((bytes + 7) / 8);
    return {owner->data(), nullptr, owner->size() * 8, owner};
}
struct Fixture {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_context *ctx = ggml_init({ggml_tensor_overhead() * 16 + 4096, nullptr, true});
    ggml_backend_buffer_t buffer;
    PagedKvPool pool{16,4,128};
    SeqSlotManager manager{pool,512};
    DeepSeek4PagedCache cache;
    PagedMtpCohortRows manifest;
    std::array<std::vector<int32_t>,4> proposals;
    int committed = 0, discarded = 0, poisoned = 0, lease_retired = 0;
    bool observation_success = true;
    std::function<void()> on_commit;
    Fixture() {
        assert(backend && ctx);
        cache.plan.slots = 4; cache.plan.max_ctx = 512;
        cache.plan.physical_blocks = 16; cache.plan.max_blocks_per_sequence = 4;
        cache.engram_tokens.resize(4); cache.layers.resize(1);
        auto &layer = cache.layers[0]; layer.ratio = 2;
        layer.raw_kv = ggml_new_tensor_3d(ctx,GGML_TYPE_F16,4,128,4);
        layer.comp_kv = ggml_new_tensor_2d(ctx,GGML_TYPE_F16,4,1024);
        layer.index_comp_kv = ggml_new_tensor_2d(ctx,GGML_TYPE_F16,2,1024);
        layer.attn_compressor.state_kv = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,8,2,4);
        layer.attn_compressor.state_score = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,8,2,4);
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
        assert(buffer); ggml_backend_buffer_clear(buffer,0x11);
        std::array<PagedMtpCohortSlot,4> entries;
        SamplerCfg greedy; greedy.temp = 0;
        for (int s=0;s<4;++s) {
            auto request = manager.admit(100+s,std::vector<int32_t>(127,1),greedy);
            assert(request.status == SeqEngine::AdmitResult::Status::admitted && request.slot == s);
            assert(manager.append_prefill(s,127).ok); manager.commit_prefill(s);
            entries[size_t(s)] = {s, manager.slot(s).handle.generation, uint64_t(100+s),127,3};
            proposals[size_t(s)] = {2,3,4};
        }
        manifest = PagedMtpCohortRows::make(entries.data(),4,512);
    }
    ~Fixture() {
        ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
    }
    std::shared_ptr<DeepSeek4PagedMtpCohort> cohort() {
        DeepSeek4PagedMtpCohort::Options o;
        o.backend=backend; o.cache=&cache; o.slots=&manager;
        o.embedding=4; o.vocabulary=16; o.feature_columns=8;
        o.embed=[](const int32_t *tokens,int count,float *output) {
            for(int row=0;row<count;++row)for(int col=0;col<4;++col)output[row*4+col]=float(tokens[row]+col);
            return true;
        };
        for(auto &a:o.rollback_arenas)a=arena(DeepSeek4PagedMtpRollback::required_bytes(cache,3));
        o.lane_arena=arena(PagedMtpCohortLaneLayout(4,16,8,4).bytes);
        o.journal_bytes=64;
        o.journal_arena=arena(PagedMtpCohortJournalLayout(64).bytes);
        o.begin_observations=[this](const auto&,void *backup,size_t bytes,std::shared_ptr<void> owner) {
            assert(backup && bytes==64 && owner);
            return std::shared_ptr<void>(new int(1),[this](void *p){delete static_cast<int*>(p);++lease_retired;});
        };
        o.commit_observations=[this](const auto&,const auto&){++committed;if(on_commit)on_commit();return observation_success;};
        o.discard_observations=[this]{++discarded;};
        o.poison=[this]{++poisoned;};
        return std::make_shared<DeepSeek4PagedMtpCohort>(std::move(o));
    }
    // Execute real CPU tensor writes and the same serialized prefix producer
    // a cohort graph must emit. No model/kernel stand-in owns rollback policy.
    void evaluate(DeepSeek4PagedMtpCohort &cohort) {
        for(size_t row=0;row<cohort.rows();++row) {
            const int slot=cohort.slots()[row];
            const int position=int(cohort.positions()[row]);
            const unsigned char value=static_cast<unsigned char>(0x40+row);
            auto &layer=cache.layers[0];
            for(auto *plane:{layer.raw_kv,layer.attn_compressor.state_kv,layer.attn_compressor.state_score})
                ggml_backend_tensor_memset(plane,value,size_t(slot)*plane->nb[2],plane->nb[2]);
            if((position+1)%2==0) {
                const auto physical=cohort.block_tables()[row*4+size_t(position/128)];
                const auto compressed=size_t(physical)*64+size_t(position%128)/2;
                for(auto *plane:{layer.comp_kv,layer.index_comp_kv})
                    ggml_backend_tensor_memset(plane,value,compressed*plane->nb[1],plane->nb[1]);
            }
            cache.engram_tokens[size_t(slot)].put(position,cohort.tokens()[row]);
            const auto destination=cohort.state_snapshots().destination(row,false);
            if(destination) {
                std::vector<unsigned char> state(destination->state_bytes);
                deepseek4_paged_prefix_save(cache,uint32_t(slot),state.data(),state.size());
                // The real graph writes only tensor planes. Engram history
                // must already have been seeded by cohort.begin().
                assert(!std::memcmp(state.data(),destination->host,sizeof(DeepSeek4EngramTokens)));
                std::memcpy(destination->host+sizeof(DeepSeek4EngramTokens),
                    state.data()+sizeof(DeepSeek4EngramTokens),state.size()-sizeof(DeepSeek4EngramTokens));
            }
            for(size_t col=0;col<8;++col)cohort.verification_features()[row*8+col]=float(row*100+col);
            for(size_t col=0;col<16;++col)cohort.verification_logits()[row*16+col]=float(row*1000+col);
        }
        std::array<int32_t,12> argmax;argmax.fill(5);
        assert(cohort.publish_evaluated(argmax.data(),12,true));
    }
    void initial_state() {
        for(auto *plane:{cache.layers[0].raw_kv,cache.layers[0].comp_kv,
            cache.layers[0].index_comp_kv,cache.layers[0].attn_compressor.state_kv,
            cache.layers[0].attn_compressor.state_score}) {
            std::vector<unsigned char> bytes(ggml_nbytes(plane));
            ggml_backend_tensor_get(plane,bytes.data(),0,bytes.size());
            for(auto byte:bytes)assert(byte==0x11);
        }
        for(int s=0;s<4;++s)assert(manager.slot(s).cur_pos==127 && manager.slot(s).staged_tokens.empty());
    }
};
}
int main() {
    { Fixture f; auto c=f.cohort();
      assert(c->begin(f.manifest,f.proposals));
      assert(c->rows()==12 && c->table_stride()==4 && c->journal_images() && c->journal_merge_output());
      f.evaluate(*c);
      std::array<std::unique_ptr<DeepSeek4PagedMtpCohortTarget>,4> targets;
      const int prefixes[]{1,3,2,0};
      for(int s=0;s<4;++s) {
          targets[size_t(s)]=std::make_unique<DeepSeek4PagedMtpCohortTarget>(f.manager,s);
          assert(targets[size_t(s)]->bind(c));
          std::vector<int32_t> argmax;std::vector<float> logits,features;
          assert(!targets[size_t(s)]->commit(prefixes[s])); // Results must be consumed first.
          assert(targets[size_t(s)]->verify(f.proposals[size_t(s)],127,argmax,&logits,features));
          assert(features[0]==float(s*300) && logits[0]==float(s*3000));
          assert(targets[size_t(s)]->commit(prefixes[s]));
          targets[size_t(s)]->cancel(); // complete()'s successful cleanup preserves decision.
          assert(targets[size_t(s)]->position()==127+prefixes[s]);
          assert(f.manager.slot(s).cur_pos==127); // No host publication yet.
      }
      assert(c->finalize() && c->succeeded() && !c->poisoned());
      assert(f.committed==1 && !f.discarded && !f.poisoned && f.lease_retired==1);
      assert(c->finalize() && c->cancel());
      for(int s=0;s<4;++s) {
          assert(f.manager.slot(s).cur_pos==127+prefixes[s]);
          for(int local=0;local<3;++local)
              assert(f.cache.engram_tokens[size_t(s)].at(127+local)==(local<prefixes[s]?2+local:-1));
          std::vector<unsigned char> raw(f.cache.layers[0].raw_kv->nb[2]);
          ggml_backend_tensor_get(f.cache.layers[0].raw_kv,raw.data(),size_t(s)*raw.size(),raw.size());
          for(auto byte:raw)assert(byte==(prefixes[s]?0x40+s*3+prefixes[s]-1:0x11));
          for(int local:{0,2}) {
              const auto position=127+local;
              const auto physical=c->block_tables()[size_t(s*3+local)*4+size_t(position/128)];
              const auto compressed=size_t(physical)*64+size_t(position%128)/2;
              for(auto *plane:{f.cache.layers[0].comp_kv,f.cache.layers[0].index_comp_kv}) {
                  std::vector<unsigned char> value(plane->nb[1]);
                  ggml_backend_tensor_get(plane,value.data(),compressed*plane->nb[1],value.size());
                  for(auto byte:value)assert(byte==(local<prefixes[s]?0x40+s*3+local:0x11));
              }
          }
      }
    }
    { Fixture f;auto c=f.cohort();assert(c->begin(f.manifest,f.proposals));f.evaluate(*c);
      assert(c->cancel() && c->cancel());f.initial_state();
      assert(f.discarded==1 && !f.committed && f.lease_retired==1 && !f.poisoned);
    }
    { Fixture f;auto c=f.cohort();auto wrong=f.proposals;wrong[3].pop_back();
      assert(!c->begin(f.manifest,wrong));f.initial_state();assert(!f.poisoned);
    }
    { Fixture f;auto c=f.cohort();assert(c->begin(f.manifest,f.proposals));f.evaluate(*c);
      assert(!c->finalize());f.initial_state();assert(!f.poisoned); // Missing decisions cancel all.
    }
    { Fixture f;auto c=f.cohort();assert(c->begin(f.manifest,f.proposals));f.evaluate(*c);
      std::vector<std::unique_ptr<DeepSeek4PagedMtpCohortTarget>> targets;
      for(int slot=0;slot<4;++slot) {
          targets.push_back(std::make_unique<DeepSeek4PagedMtpCohortTarget>(f.manager,slot));
          auto &target=*targets.back();assert(target.bind(c));
          std::vector<int32_t> argmax;std::vector<float> features;
          assert(target.verify(f.proposals[size_t(slot)],127,argmax,nullptr,features));
          assert(target.commit(1));
      }
      f.observation_success=false;
      assert(!c->finalize());f.initial_state();
      assert(f.committed==1 && f.discarded==1 && !f.poisoned && f.lease_retired==1);
    }
    { Fixture f;auto c=f.cohort();assert(c->begin(f.manifest,f.proposals));f.evaluate(*c);
      std::vector<std::unique_ptr<DeepSeek4PagedMtpCohortTarget>> targets;
      for(int slot=0;slot<4;++slot) {
          targets.push_back(std::make_unique<DeepSeek4PagedMtpCohortTarget>(f.manager,slot));
          auto &target=*targets.back();assert(target.bind(c));
          std::vector<int32_t> argmax;std::vector<float> features;
          assert(target.verify(f.proposals[size_t(slot)],127,argmax,nullptr,features));
          assert(target.commit(1));
      }
      // Force a real reservation-generation failure AFTER journal acceptance.
      // Earlier host commits cannot be undone: publication must fail/poison.
      f.on_commit=[&]{f.manager.retire(2);};
      assert(!c->finalize() && c->poisoned() && !c->succeeded() && f.poisoned);
    }
    { Fixture f;auto c=f.cohort();assert(c->begin(f.manifest,f.proposals));f.evaluate(*c);
      f.manager.retire(0);
      SamplerCfg greedy;greedy.temp=0;
      auto replacement=f.manager.admit(999,{1},greedy);assert(replacement.slot==0);
      assert(f.manager.append_prefill(0,1).ok);f.manager.commit_prefill(0);
      assert(!c->cancel() && c->poisoned() && f.poisoned);
      assert(f.manager.slot(0).cur_pos==1 && f.manager.slot(0).staged_tokens.empty());
    }
    std::puts("PASS real CPU KV rollback/reservations: independent prefixes, deferred publication, cancel, failed begin, generation reuse");
}
