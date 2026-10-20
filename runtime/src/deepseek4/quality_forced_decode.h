#pragma once
// Explicit offline diagnostic only: preserve teacher token IDs while exercising
// the normal do_decode forward path. Never enabled by HTTP/API request fields.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace luce::deepseek4::quality {
struct ForcedDecode {
  std::vector<int32_t> tokens;
  std::string prefix;
  size_t offset = 0;
  ForcedDecode(int count, int vocab) {
    const char *ids = std::getenv("LUCE_DS41_QUALITY_FORCE_TOKENS");
    const char *path = std::getenv("LUCE_DS41_QUALITY_DECODE_LOGITS_PREFIX");
    if (!ids && !path)
      return;
    if (!ids || !path || !*path || count < 1 || count > 32)
      throw std::runtime_error("quality decode requires paired diagnostic "
                               "options and 1..32 outputs");
    std::istringstream input(ids);
    long long token;
    while (input >> token) {
      if (token < 0 || token >= vocab || tokens.size() >= size_t(count))
        throw std::runtime_error("quality forced token bounds");
      tokens.push_back(int32_t(token));
    }
    if (!input.eof() || tokens.size() != size_t(count))
      throw std::runtime_error("quality forced token count");
    prefix = path;
    if (const char *raw = std::getenv("LUCE_DS41_QUALITY_LOGITS_OFFSET")) {
      std::string value(raw);
      size_t consumed = 0;
      auto number = std::stoull(value, &consumed);
      if (value.empty() || value[0] == '-' || consumed != value.size() ||
          number > 1000000)
        throw std::runtime_error("quality logits offset");
      offset = size_t(number);
    }
  }
  bool active() const { return !tokens.empty(); }
  void dump(int step, int position, const std::vector<float> &logits) const {
    if (!active())
      return;
    if (step < 0 || size_t(step) >= tokens.size() || logits.empty())
      throw std::runtime_error("quality logits bounds");
    for (float value : logits)
      if (!std::isfinite(value))
        throw std::runtime_error("quality nonfinite logits");
    const std::string path =
        prefix + "-" + std::to_string(offset + size_t(step)) + ".bin";
    FILE *file = std::fopen(path.c_str(), "wbx");
    if (!file)
      throw std::runtime_error("quality logits exclusive create failed");
    const bool written = std::fwrite(logits.data(), sizeof(float),
                                     logits.size(), file) == logits.size();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed)
      throw std::runtime_error("quality logits write failed");
    std::fprintf(stderr,
                 "[ds41-quality-decode] index=%zu position=%d phase=%s "
                 "values=%zu file=%s\n",
                 offset + size_t(step), position,
                 step == 0 ? "prefill_seed" : "q1_decode", logits.size(),
                 path.c_str());
  }
};
} // namespace luce::deepseek4::quality
