#include "deepseek4/expert_quantizer_source.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace luce::deepseek4::quantization;
static size_t locked_kib() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.starts_with("VmLck:")) {
      std::istringstream s(line.substr(6));
      size_t n;
      s >> n;
      return n;
    }
  throw std::runtime_error("VmLck missing");
}
int main() {
  const auto before = locked_kib();
  std::unique_ptr<Candidate> retained;
  {
    auto arena = std::make_shared<PinnedQuantArena>();
    assert(locked_kib() >= before + 65536);
    std::vector<uint8_t> w(256), s(16, 127);
    for (size_t k = 0; k < w.size(); ++k)
      w[k] = k;
    NativeProjection src{2, 256, w, s};
    std::vector<float> importance(256, 1);
    auto encoded =
        encode(src, 16, importance, [] { return true; }, arena->resource());
    assert(encoded.payload.get_allocator().resource() == arena->resource());
    CompactProjection heap;
    bool rejected = false;
    try {
      heap = std::move(encoded);
    } catch (...) {
      rejected = true;
    }
    assert(rejected);
    bool bounded = false;
    try {
      (void)arena->resource()->allocate(PinnedQuantArena::reservation + 1);
    } catch (const std::bad_alloc &) {
      bounded = true;
    }
    assert(bounded);
    retained = std::make_unique<Candidate>(arena->resource());
    retained->resource_owner = arena;
    retained->weights[0] = std::move(encoded);
  }
  assert(locked_kib() >= before + 65536);
  retained.reset();
  assert(locked_kib() == before);
  std::puts("PASS actual64MiBVmLck, pinnedpayloadallocator, noheapfallback, "
            "allocatorlease rejection, retainedcandidatelease, release");
}
