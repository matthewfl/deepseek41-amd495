#include "ds41/expert_cache.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
std::size_t rss() {
  std::ifstream f("/proc/self/statm");
  std::size_t total = 0, resident = 0;
  f >> total >> resident;
  return resident * static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: ds41-cache-probe CATALOG");
    ds41::ExpertStore store(argv[1]);
    const auto bytes = store.expert_bytes({ds41::ExpertFamily::main, 0, 0});
    ds41::ExpertCache cache(
        store.source_identity(), 3 * bytes, 2,
        [&](const ds41::RepresentationKey &k, std::stop_token stop) {
          if (k.format != "e2m1_ue8m0_block32" ||
              k.quantizer_version != "official")
            throw std::runtime_error("native-only probe");
          return store.load(k.expert, stop);
        });
    const auto before = rss();
    auto start = std::chrono::steady_clock::now();
    for (int expert = 0; expert < 3; ++expert) {
      ds41::RepresentationKey key{{ds41::ExpertFamily::main, 0, expert},
                                  "e2m1_ue8m0_block32",
                                  "official"};
      {
        auto ticket = cache.request(key, bytes);
        auto version = ticket.get();
        if (version->blob().data.size() != bytes)
          throw std::runtime_error("wrong native size");
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    const auto loaded = rss();
    const auto used = cache.stats();
    cache.set_budget(0);
    cache.trim();
    const auto after = rss();
    const auto empty = cache.stats();
    if (empty.resident_bytes || empty.reserved_bytes || empty.resident_versions)
      throw std::runtime_error("cache did not release all versions");
    std::cout << "{\"status\":\"PASS\",\"native_experts\":3,\"resident_payload_"
                 "bytes\":"
              << used.resident_bytes << ",\"rss_before\":" << before
              << ",\"rss_loaded\":" << loaded << ",\"rss_after_trim\":" << after
              << ",\"payload_bytes_after_trim\":" << empty.resident_bytes
              << ",\"load_allocate_hash_ms\":" << ms
              << ",\"scope\":\"CPU payload cache; buffered IO; not GPU pinned "
                 "slab reclamation or inference TPS\"}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
