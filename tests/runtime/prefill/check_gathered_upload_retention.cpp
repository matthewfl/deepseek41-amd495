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
  DeepSeek4EngramRuntime runtime;
  std::string error;
  assert(runtime.init(w, path, &error));
  unlink(path);
  NumericUploadLayout layout;
  layout.keys = 2 * 5 * 6144;
  layout.reader_bytes = DeepSeek4EngramReadScratch::required_bytes(1, 2, 24);
  const size_t bytes = layout.bytes();
  auto ticket = binding.reserve(ggml_cuda_workspace_page_charge(bytes),
                                ggml_cuda_workspace_kind::HostGraphBuffer);
  auto owner = PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
  NumericUploadLayout::Views views;
  layout.bind(owner->data(), &views);
  auto reader = pinned_shared_owner<DeepSeek4EngramReadScratch>(
      pool, owner, views.reader, layout.reader_bytes, 1, 2, 24);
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
