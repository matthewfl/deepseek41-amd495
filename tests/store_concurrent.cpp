#include "ds41/expert_store.hpp"
#include <atomic>
#include <barrier>
#include <iostream>
#include <thread>
#include <vector>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  try {
    ds41::ExpertStore store(argv[1]);
    std::vector<ds41::ExpertId> ids{{ds41::ExpertFamily::main, 0, 0},
                                    {ds41::ExpertFamily::main, 0, 1},
                                    {ds41::ExpertFamily::mtp, 0, 0}};
    std::vector<std::string> hashes;
    for (auto id : ids)
      hashes.push_back(store.load(id)->sha256);
    std::barrier start(8);
    std::atomic<bool> good{true};
    std::vector<std::thread> pool;
    for (int worker = 0; worker < 8; ++worker)
      pool.emplace_back([&, worker] {
        start.arrive_and_wait();
        try {
          for (int i = 0; i < 20; ++i) {
            const auto index = static_cast<std::size_t>((i + worker) % 3);
            auto data = store.load(ids[index]);
            if (data->sha256 != hashes[index] ||
                data->data.size() != store.expert_bytes(ids[index]))
              good = false;
          }
        } catch (...) {
          good = false;
        }
      });
    for (auto &thread : pool)
      thread.join();
    if (!good)
      return 1;
    std::cout << "PASS\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
