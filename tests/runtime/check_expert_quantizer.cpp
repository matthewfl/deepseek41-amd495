#include "deepseek4/expert_quantizer.h"
#include "ggml-quants.h"
#include "ggml.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace luce::deepseek4::quantization;
int main() {
  constexpr size_t rows = 3, cols = 512;
  std::vector<uint8_t> w(rows * cols / 2), s(rows * cols / 32, 127);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = uint8_t(i * 37 + 11);
  NativeProjection native{rows, cols, w, s};
  native.validate();
  std::vector<float> row(cols), importance(cols);
  for (size_t k = 0; k < cols; ++k)
    importance[k] = .1f + float(k % 17);
  native.decode_row(0, row);
  constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (size_t k = 0; k < cols; ++k) {
    const auto c = (w[k / 2] >> (4 * (k & 1))) & 15;
    assert(row[k] == (c & 8 ? -levels[c & 7] : levels[c & 7]));
  }
  for (int type : {int(GGML_TYPE_IQ2_XXS), int(GGML_TYPE_Q2_K), int(GGML_TYPE_Q1_0), int(GGML_TYPE_Q2_0)}) {
    auto packed = encode(native, type, importance, [] { return true; });
    packed.validate();
    std::vector<uint8_t> direct(packed.payload.size());
    std::vector<float> all(rows * cols), decoded(cols);
    for (size_t r = 0; r < rows; ++r)
      native.decode_row(r, {all.data() + r * cols, cols});
    assert(ggml_quantize_chunk(ggml_type(type), all.data(), direct.data(), 0,
                               rows, cols, importance.data()) == direct.size());
    assert(std::equal(direct.begin(), direct.end(), packed.payload.begin(),
                      packed.payload.end()));
    for (size_t r = 0; r < rows; ++r) {
      packed.decode_row(r, decoded);
      for (float x : decoded)
        assert(std::isfinite(x));
    }
    int checkpoints = 0;
    bool stopped = false;
    try {
      encode(native, type, importance, [&] { return ++checkpoints < 3; });
    } catch (const Cancelled &) {
      stopped = true;
    }
    assert(stopped);
  }
  s[0] = 255;
  bool rejected = false;
  try {
    native.validate();
  } catch (...) {
    rejected = true;
  }
  assert(rejected);
  std::puts("PASS native FP4 decode, ggml IQ2/Q2 byte equivalence, finite "
            "decode, row cancellation, invalid source");
}
