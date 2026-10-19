#include "ds41/expert_store.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char **argv) {
  try {
    if (argc < 5 || argc > 6)
      throw std::runtime_error(
          "usage: ds41-expert-probe CATALOG main|mtp LAYER EXPERT [REPEATS]");
    auto integer = [](const char *s) {
      char *end = nullptr;
      const auto n = std::strtol(s, &end, 10);
      if (!*s || *end || n < 0 || n > 100000)
        throw std::runtime_error("invalid integer argument");
      return int(n);
    };
    std::string family = argv[2];
    if (family != "main" && family != "mtp")
      throw std::runtime_error("invalid family");
    ds41::ExpertId id{family == "main" ? ds41::ExpertFamily::main
                                       : ds41::ExpertFamily::mtp,
                      integer(argv[3]), integer(argv[4])};
    const int repeat = argc == 6 ? integer(argv[5]) : 1;
    if (repeat < 1 || repeat > 100)
      throw std::runtime_error("repeats must be 1..100");
    ds41::ExpertStore store(argv[1]);
    std::string hash;
    for (int i = 0; i < repeat; ++i) {
      auto start = std::chrono::steady_clock::now();
      auto blob = store.load(id);
      double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - start)
                      .count();
      if (!hash.empty() && hash != blob->sha256)
        throw std::runtime_error("repeated expert read changed payload");
      hash = blob->sha256;
      std::cout << "{\"family\":\"" << family << "\",\"layer\":" << id.layer
                << ",\"expert\":" << id.expert << ",\"iteration\":" << i
                << ",\"bytes\":" << blob->data.size()
                << ",\"parts\":" << blob->parts.size()
                << ",\"load_allocate_hash_ms\":" << ms << ",\"sha256\":\""
                << hash << "\",\"source_identity\":\""
                << store.source_identity() << "\"}\n";
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
