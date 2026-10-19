#include "ds41/expert_store.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: ds41-tensor-probe CATALOG NAME OFFSET BYTES");
    auto number = [](const char *arg) {
      std::string s(arg);
      std::size_t n{};
      auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
      if (ec != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument("invalid offset/size");
      return n;
    };
    ds41::ExpertStore store(argv[1]);
    auto t = store.read_tensor(argv[2], number(argv[3]), number(argv[4]));
    std::cout << "{\"bytes\":" << t.data.size()
              << ",\"offset\":" << t.slice_offset
              << ",\"tensor_bytes\":" << t.tensor_bytes << ",\"sha256\":\""
              << t.sha256 << "\"}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
