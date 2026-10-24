#ifdef NDEBUG
#error assertions required
#endif
#include "deepseek4/deepseek4_graph.cpp"
#include "common/mandatory_workspace_cuda_provider.h"
#include "workspace-provider.h"
#include <cassert>
#include <numeric>
using namespace luce::common;
static void check_engram(const std::shared_ptr<PinnedOwnerPool> &pool,
                         const std::shared_ptr<MandatoryWorkspaceBank> &bank,
                         ggml_cuda_workspace_binding &binding) {
  setenv("LUCE_DS41_ENGRAM_NO_PREFETCH", "1", 1);
  setenv("LUCE_DS41_ENGRAM_DECODE_READERS", "1", 1);
  DeepSeek4Weights w;
  w.n_vocab = 129280;
  auto &e = w.engram;
  e.layer_ids = {1, 14};
  e.n_heads = 8;
  e.key_len = 256;
  e.max_ngram = 4;
  e.pad_id = 0;
  e.token_map.resize(w.n_vocab);
  std::iota(e.token_map.begin(), e.token_map.end(), 0);
  e.multipliers = {3, 5, 7, 9, 11, 13, 15, 17};
  e.primes.assign(48, 11);
  e.offsets.resize(48);
  for (int layer = 0; layer < 2; ++layer)
    for (int j = 0; j < 24; ++j)
      e.offsets[layer * 24 + j] = j * 11;
  e.rows = {264, 264};
  e.tables = {{1, 0, 264, 264, 0}, {14, 0, 264, 264, 0}};
  char path[] = "/tmp/ds41-gather-history-XXXXXX";
  const int fd = mkstemp(path);
  assert(fd >= 0);
  uint8_t raw[264];
  for (int row = 0; row < 264; ++row) {
    for (int j = 0; j < 256; ++j)
      raw[j] = uint8_t((row + j) % 120);
    std::memset(raw + 256, 127, 8);
    assert(write(fd, raw, 264) == 264);
  }
  close(fd);
  auto runtime_owner=std::make_shared<DeepSeek4EngramRuntime>();
  auto &runtime=*runtime_owner;
  std::string error;
  assert(runtime.init(w, path, &error));
  const int corrupt_fd=open(path,O_RDWR);
  assert(corrupt_fd>=0);
  unlink(path);
  NumericUploadLayout layout;
  layout.keys = 2 * 5 * 6144;
  layout.reader_bytes = DeepSeek4EngramReadScratch::required_bytes(5, 2, 24);
  const size_t bytes = layout.bytes();
  auto ticket = binding.reserve(ggml_cuda_workspace_page_charge(bytes),
                                ggml_cuda_workspace_kind::HostGraphBuffer);
  auto owner = PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
  NumericUploadLayout::Views views;
  layout.bind(owner->data(), &views);
  auto reader = pinned_shared_owner<DeepSeek4EngramReadScratch>(
      pool, owner, views.reader, layout.reader_bytes, 5, 2, 24);
  DeepSeek4EngramTokens old_context[3], new_context[3];
  int next_position[3]{};
  const int slots[5] = {0, 1, 0, 2, -1};
  std::vector<float> expected(layout.keys), lane;
  for (int round = 0; round < 40; ++round) {
    std::fill(expected.begin(), expected.end(), 0.f);
    std::fill(views.keys.begin(), views.keys.end(), 0.f);
    for (int i = 0; i < 5; ++i) {
      if (slots[i] < 0)
        continue;
      const int slot = slots[i], position = next_position[slot]++;
      const int32_t token = round * 17 + i;
      lane.resize(2 * 6144);
      assert(runtime.prepare(old_context[slot], &token, position, 1,
                             lane.data(), &error));
      for (int layer = 0; layer < 2; ++layer) {
        std::copy_n(lane.data() + layer * 6144, 6144,
                    expected.data() + (layer * 5 + i) * 6144);
        assert(runtime.read_layer(new_context[slot], &token, position, 1, layer,
                                  views.keys.data() + (layer * 5 + i) * 6144,
                                  &error, reader.get()));
      }
      new_context[slot].put(position, token);
    }
    assert(!std::memcmp(expected.data(), views.keys.data(), layout.keys * 4));
    assert(!std::memcmp(old_context, new_context, sizeof(old_context)));
  }
  {
    auto worker=pinned_shared_owner<PagedEngramWorker>(pool);
    {
    NumericUploadLayout seed_layout;
    seed_layout.keys=12*runtime.key_floats();
    seed_layout.reader_bytes=DeepSeek4EngramReadScratch::required_bytes(5,2,24);
    auto seed_ticket=binding.reserve(ggml_cuda_workspace_page_charge(seed_layout.bytes()),ggml_cuda_workspace_kind::HostGraphBuffer);
    auto seed_owner=PinnedGraphMetadata::create(pool,seed_layout.bytes(),std::move(seed_ticket));
    NumericUploadLayout::Views seed_views;seed_layout.bind(seed_owner->data(),&seed_views);
    auto seed_reader=pinned_shared_owner<DeepSeek4EngramReadScratch>(pool,seed_owner,seed_views.reader,seed_layout.reader_bytes,5,2,24);
    PagedEngramSeedRead seed(worker,seed_owner,seed_reader,seed_views.keys.data());
    // Independent serial oracle across wraparound. The known seed is read
    // first without publishing history, then the SAME worker merges the
    // suffix into a separate admitted graph payload without re-reading seed.
    for(int q:{1,2,3,5}) {
      DeepSeek4EngramTokens actual[1],reference[1];
      for(int round=0;round<24;++round) {
        int32_t ids[5],slots[5]{};int64_t positions[5];
        std::vector<float> expected(size_t(2*q)*runtime.key_floats());
        for(int j=0;j<q;++j) {
          ids[j]=(round*17+j)%w.n_vocab;positions[j]=round*q+j;
          std::vector<float> one(2*runtime.key_floats());
          assert(runtime.prepare(reference[0],ids+j,int(positions[j]),1,one.data(),&error));
          for(int layer=0;layer<2;++layer)std::copy_n(one.data()+layer*runtime.key_floats(),runtime.key_floats(),expected.data()+(layer*q+j)*runtime.key_floats());
        }
        auto before=actual[0];
        assert(seed.start(runtime_owner,actual[0],ids[0],int(positions[0]),0));
        const float *first=seed.take(&runtime,actual[0],ids[0],int(positions[0]),0);
        assert(first&&!std::memcmp(&before,actual,sizeof(before)));
        assert(worker->completed_read_calls()==2);
        assert(worker->start(runtime_owner,owner,reader,views.keys.data(),expected.size(),actual,1,ids,positions,slots,q,first));
        assert(worker->finish(actual,1,nullptr,nullptr,&error));
        assert(worker->completed_read_calls()==size_t(q==1?0:2));
        assert(!std::memcmp(expected.data(),views.keys.data(),expected.size()*sizeof(float)));
        assert(!std::memcmp(actual,reference,sizeof(actual)));
      }
    }
    // Token, position, slot and full history mismatches all discard the read.
    DeepSeek4EngramTokens mismatch;
    for(int variant=0;variant<5;++variant) {
      assert(seed.start(runtime_owner,mismatch,7,0,0));auto changed=mismatch;
      if(variant==3)changed.put(63,9);
      assert(!seed.take(variant==4?nullptr:&runtime,changed,variant==0?8:7,variant==1?1:0,variant==2?1:0));
      for(int j=0;j<DeepSeek4EngramTokens::kSize;++j)assert(mismatch.token[j]==-1&&mismatch.pos[j]==-1);
    }
    assert(seed.start(runtime_owner,mismatch,7,0,0));seed.cancel();seed.cancel();
    assert(!seed.take(&runtime,mismatch,7,0,0));
    // Failed seed I/O cannot publish histories or poison a later full read.
    uint8_t saved;assert(pread(corrupt_fd,&saved,1,0)==1);uint8_t bad=127;
    for(int row=0;row<264;++row)assert(pwrite(corrupt_fd,&bad,1,off_t(row)*264)==1);
    assert(seed.start(runtime_owner,mismatch,7,0,0));assert(!seed.take(&runtime,mismatch,7,0,0));
    for(int row=0;row<264;++row){uint8_t code=uint8_t(row%120);assert(pwrite(corrupt_fd,&code,1,off_t(row)*264)==1);}
    // A successful seed followed by failed suffix I/O remains transactional.
    int32_t ids[3]{7,8,9},same_slot[3]{};int64_t pp[3]{0,1,2};
    assert(seed.start(runtime_owner,mismatch,7,0,0));
    const float *first=seed.take(&runtime,mismatch,7,0,0);assert(first);
    for(int row=0;row<264;++row)assert(pwrite(corrupt_fd,&bad,1,off_t(row)*264)==1);
    assert(worker->start(runtime_owner,owner,reader,views.keys.data(),6*runtime.key_floats(),&mismatch,1,ids,pp,same_slot,3,first));
    assert(!worker->finish(&mismatch,1));
    for(int j=0;j<DeepSeek4EngramTokens::kSize;++j)assert(mismatch.token[j]==-1&&mismatch.pos[j]==-1);
    for(int row=0;row<264;++row){uint8_t code=uint8_t(row%120);assert(pwrite(corrupt_fd,&code,1,off_t(row)*264)==1);}
    // The unchanged complete-read fallback still works after seed/suffix errors.
    auto oracle=mismatch;std::vector<float> full(6*runtime.key_floats());
    assert(runtime.prepare(oracle,ids,0,3,full.data(),&error));
    assert(worker->start(runtime_owner,owner,reader,views.keys.data(),full.size(),&mismatch,1,ids,pp,same_slot,3));
    assert(worker->finish(&mismatch,1));assert(!std::memcmp(full.data(),views.keys.data(),full.size()*sizeof(float)));
    assert(!std::memcmp(&mismatch,&oracle,sizeof(oracle)));
    assert(seed.reused()==97);
    // Early exact cohorts retain private history until the old consumer point.
    for(int position:{3,63})for(int q:{1,2,3,4,5}) {
      DeepSeek4EngramTokens history,oracle;
      for(int i=0;i<3;++i){history.put(position-3+i,10+i);oracle.put(position-3+i,10+i);}
      const auto before=history;int32_t tokens[5]{7,8,9,10,11};
      std::vector<float>expected(size_t(2*q)*runtime.key_floats()),output(expected.size());
      assert(runtime.prepare(oracle,tokens,position,q,expected.data(),&error));
      assert(seed.start(runtime_owner,history,tokens[0],position,1));
      assert(seed.start_cohort(runtime_owner,history,tokens,q,position,1));
      assert(seed.matches_cohort(&runtime,history,tokens,q,position,1));
      assert(!seed.matches_cohort(&runtime,history,tokens,q,position,0));
      assert(!seed.matches_cohort(&runtime,history,tokens,q,position+1,1));
      auto changed=history;changed.put(position-1,88);
      assert(!seed.matches_cohort(&runtime,changed,tokens,q,position,1));
      auto different=std::array<int32_t,5>{7,8,9,10,11};different[q-1]++;
      assert(!seed.matches_cohort(&runtime,history,different.data(),q,position,1));
      assert(!std::memcmp(&history,&before,sizeof(history)));
      assert(seed.finish_cohort(history,output.data(),output.size()));
      assert(output==expected && !std::memcmp(&history,&oracle,sizeof(history)));
      assert(worker->completed_read_calls()==size_t(q==1?0:2));
      assert(seed.start(runtime_owner,before,tokens[0],position,1));
      assert(seed.start_cohort(runtime_owner,before,tokens,q,position,1));seed.cancel();seed.cancel();
      assert(!seed.matches_cohort(&runtime,before,tokens,q,position,1));
    }
    // A mismatched early cohort drains and the ordinary late path stays exact.
    {
      DeepSeek4EngramTokens history,oracle;int32_t tokens[3]{7,8,9};
      int64_t pp[3]{0,1,2};int32_t slots[3]{};
      std::vector<float>expected(6*runtime.key_floats());
      assert(runtime.prepare(oracle,tokens,0,3,expected.data(),&error));
      assert(seed.start(runtime_owner,history,tokens[0],0,0));
      assert(seed.start_cohort(runtime_owner,history,tokens,3,0,0));
      assert(!seed.take(&runtime,history,99,0,0));
      assert(worker->start(runtime_owner,owner,reader,views.keys.data(),expected.size(),&history,1,tokens,pp,slots,3));
      assert(worker->finish(&history,1));
      assert(!std::memcmp(expected.data(),views.keys.data(),expected.size()*4));
      assert(!std::memcmp(&history,&oracle,sizeof(history)));
    }
    // Failure of an early cohort cannot publish its history or output payload.
    {
      DeepSeek4EngramTokens history;const auto before=history;int32_t tokens[3]{7,8,9};
      std::vector<float>output(6*runtime.key_floats(),-123.f);const auto unchanged=output;
      for(int row=0;row<264;++row)assert(pwrite(corrupt_fd,&bad,1,off_t(row)*264)==1);
      assert(seed.start(runtime_owner,history,tokens[0],0,0));
      assert(seed.start_cohort(runtime_owner,history,tokens,3,0,0));
      assert(!seed.finish_cohort(history,output.data(),output.size()));
      assert(output==unchanged && !std::memcmp(&history,&before,sizeof(history)));
      for(int row=0;row<264;++row){uint8_t code=uint8_t(row%120);assert(pwrite(corrupt_fd,&code,1,off_t(row)*264)==1);}
    }
    // Compare the same real reader with a synthetic independent setup interval.
    // This demonstrates overlap mechanics, not a production I/O forecast.
    for(bool early:{false,true}) {
      DeepSeek4EngramTokens history;int32_t tokens[3]{7,8,9};
      std::vector<float>output(6*runtime.key_floats());
      assert(seed.start(runtime_owner,history,tokens[0],0,0));
      if(early)assert(seed.start_cohort(runtime_owner,history,tokens,3,0,0));
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      if(!early)assert(seed.start_cohort(runtime_owner,history,tokens,3,0,0));
      uint64_t read_us=0,wait_us=0;
      assert(seed.finish_cohort(history,output.data(),output.size(),&read_us,&wait_us));
      std::printf("DIAGNOSTIC cohort setup_us=3000 early=%d read_us=%llu exposed_wait_us=%llu\n",
          int(early),(unsigned long long)read_us,(unsigned long long)wait_us);
    }

    }
    // Independent serial prepare oracle: batching must preserve numerical
    // bytes and ring history across wraparound, not just return success.
    for (int q : {1,2,3,5}) {
      DeepSeek4EngramTokens cohort[1], reference[1];
      for (int round=0; round<40; ++round) {
        int32_t ids[5], ss[5]{}; int64_t pp[5];
        std::vector<float> expected(2*q*runtime.key_floats());
        for(int j=0;j<q;++j) {
          ids[j]=(round*31+j)%w.n_vocab; pp[j]=round*q+j;
          std::vector<float> serial(2*runtime.key_floats());
          assert(runtime.prepare(reference[0],ids+j,int(pp[j]),1,serial.data(),&error));
          for(int layer=0;layer<2;++layer)
            std::copy_n(serial.data()+layer*runtime.key_floats(),runtime.key_floats(),
              expected.data()+(layer*q+j)*runtime.key_floats());
        }
        assert(worker->start(runtime_owner,owner,reader,views.keys.data(),expected.size(),cohort,1,ids,pp,ss,q));
        assert(worker->finish(cohort,1,nullptr,nullptr,&error));
        assert(worker->completed_read_calls()==2);
        assert(!std::memcmp(expected.data(),views.keys.data(),expected.size()*sizeof(float)));
        assert(!std::memcmp(cohort,reference,sizeof(cohort)));
        // Drain/cancellation cannot publish tentative context to the caller.
        auto before=cohort[0];
        for(int j=0;j<q;++j)pp[j]+=q;
        assert(worker->start(runtime_owner,owner,reader,views.keys.data(),expected.size(),cohort,1,ids,pp,ss,q));
        assert(worker->finish());
        assert(!std::memcmp(&before,cohort,sizeof(before)));
      }
    }
    DeepSeek4EngramTokens actual[5],oracle[5],before[5];
    int next[5]{};
    uint64_t read_us=0,wait_us=0;
    for(int round=0;round<40;++round)for(size_t lanes=1;lanes<=5;++lanes) {
      std::array<int32_t,5>slots{},tokens{};
      std::array<int64_t,5>positions{};
      for(size_t lane=0;lane<lanes;++lane) {
        slots[lane]=lane==4?-1:int((lane/2+round)%5);
        if(slots[lane]<0)continue;
        positions[lane]=next[slots[lane]]++;
        tokens[lane]=int32_t((round*13+int(lane))%int(w.n_vocab));
      }
      const size_t floats=size_t(runtime.n_layers())*lanes*runtime.key_floats();
      std::vector<float>expected_async(floats,0.f);
      for(size_t lane=0;lane<lanes;++lane)if(slots[lane]>=0) {
        for(int layer=0;layer<runtime.n_layers();++layer)
          assert(runtime.read_layer(oracle[slots[lane]],tokens.data()+lane,int(positions[lane]),1,layer,
            expected_async.data()+(size_t(layer)*lanes+lane)*runtime.key_floats(),&error,reader.get()));
        oracle[slots[lane]].put(int(positions[lane]),tokens[lane]);
      }
      std::memcpy(before,actual,sizeof(before));
      assert(worker->start(runtime_owner,owner,reader,views.keys.data(),floats,actual,5,tokens.data(),positions.data(),slots.data(),lanes));
      assert(worker->thread_id()!=std::this_thread::get_id());
      assert(!worker->start(runtime_owner,owner,reader,views.keys.data(),floats,actual,5,tokens.data(),positions.data(),slots.data(),lanes));
      // Simulate independent bounded page-map preparation before consuming keys.
      std::array<int32_t,128>map{};std::iota(map.begin(),map.end(),round);assert(map[127]==round+127);
      assert(!std::memcmp(before,actual,sizeof(before)));
      assert(worker->finish(actual,5,&read_us,&wait_us,&error));
      if (lanes == 3) assert(worker->completed_read_calls() == 6); // mixed-slot fallback
      assert(!std::memcmp(expected_async.data(),views.keys.data(),floats*sizeof(float)));
      assert(!std::memcmp(oracle,actual,sizeof(actual)));
    }
    int32_t token=3,slot=0;int64_t position=next[0];
    std::memcpy(before,actual,sizeof(before));
    // An abandoned caller drains its job without publishing mutated history.
    { PagedEngramWorker::Drain drain(worker.get());
      assert(worker->start(runtime_owner,owner,reader,views.keys.data(),2*runtime.key_floats(),actual,5,&token,&position,&slot,1)); }
    assert(!std::memcmp(before,actual,sizeof(before)));
    assert(ftruncate(corrupt_fd,0)==0);
    int32_t failure_tokens[3]={3,5,7}, failure_slots[3]={0,0,0};
    int64_t failure_positions[3]={position,position+1,position+2};
    assert(worker->start(runtime_owner,owner,reader,views.keys.data(),6*runtime.key_floats(),actual,5,
      failure_tokens,failure_positions,failure_slots,3));
    std::weak_ptr<void>leased_owner=owner,leased_reader=reader,leased_runtime=runtime_owner;
    owner.reset();reader.reset();runtime_owner.reset();
    assert(!leased_owner.expired()&&!leased_reader.expired()&&!leased_runtime.expired());
    assert(!worker->finish(actual,5,&read_us,&wait_us,&error)&&!error.empty());
    assert(leased_owner.expired()&&leased_reader.expired()&&leased_runtime.expired());
    assert(bank->snapshot().physical==0);
    assert(!std::memcmp(before,actual,sizeof(before)));
    assert(worker->finish());
  }
  close(corrupt_fd);
  std::puts("PASS homogeneous q1/2/3/5 two batches exact serial prepare oracle, cancellation and q3 failure; persistent gathered worker 1..5 lanes exact keys/history, same-slot chronology, passive lane, separate read thread, busy rejection, cancel drain and read failure");
  std::puts("PASS actualEngramRuntime40interleaved5lane rounds oldprepare "
            "vsadmittedread_layer exactkeys/history includingtailringwrap");
}
int main() {
  auto pool = PinnedOwnerPool::create();
  auto bank = MandatoryWorkspaceBank::create_pinned(pool, 64u << 20);
  auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(
      pool, bank, 4096, pool);
  ggml_cuda_workspace_binding binding;
  assert(binding.set(provider));
  check_engram(pool, bank, binding);
  assert(bank->snapshot().physical == 0);
  Ds4FusedVerifyCache::Extra extra;
  extra.pinned_upload_layout.keys = 1024;
  auto ticket =
      binding.reserve(4096, ggml_cuda_workspace_kind::HostGraphBuffer);
  auto owner = PinnedGraphMetadata::create(pool, 4096, std::move(ticket));
  std::weak_ptr<void> weak = owner;
  extra.pinned_upload_owner = owner;
  owner.reset();
  for (int i = 0; i < 1000; ++i) {
    extra.q = 5;
    extra.reset(true);
    assert(!extra.q && extra.pinned_upload_owner && !weak.expired() &&
           extra.pinned_upload_layout.keys == 1024 &&
           bank->snapshot().physical == 4096);
  }
  extra.reset();
  assert(weak.expired() && !extra.pinned_upload_owner &&
         bank->snapshot().physical == 0);
  assert(binding.set(nullptr));
  provider->context_destroyed();
  assert(bank->snapshot().used == 0);
  std::puts("PASS actual gathered Extra1000shape resets retain "
            "admittedphysicalowner, finaldestroy refunds; CPU/noGPU");
}
