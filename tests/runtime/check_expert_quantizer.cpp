#include "deepseek4/expert_quantizer.h"
#include "ggml-quants.h"
#include "ggml.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
using namespace luce::deepseek4::quantization;
int main() {
  for (unsigned configured:{1u,8u,16u}) {
    assert(iq1_row_worker_limit(configured,false)==configured);
    assert(iq1_row_worker_limit(configured,true)==std::min(configured,2u));
  }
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
  for (int type : {int(GGML_TYPE_IQ2_XXS), int(GGML_TYPE_Q2_K), int(GGML_TYPE_IQ1_S)}) {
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
  // Parallel jobs retain the exact per-row ggml codec and disjoint output
  // slices. Errors/cancellation drain all borrowed callbacks before returning.
  {
    constexpr size_t parallel_rows=64;
    std::vector<uint8_t> weights(parallel_rows*cols/2),scales(parallel_rows*cols/32,125);
    for(size_t i=0;i<weights.size();++i)weights[i]=uint8_t(i*31+i/17);
    NativeProjection source{parallel_rows,cols,weights,scales};
    auto serial=encode(source,GGML_TYPE_IQ1_S,importance,[]{return true;},std::pmr::get_default_resource(),1);
    for(unsigned workers:{2u,8u,16u}) {
      auto parallel=encode(source,GGML_TYPE_IQ1_S,importance,[]{return true;},std::pmr::get_default_resource(),workers);
      assert(serial.payload==parallel.payload);
      std::atomic<int> checkpoints=0;
      bool cancelled=false;
      try {encode(source,GGML_TYPE_IQ1_S,importance,[&]{return checkpoints.fetch_add(1)<7;},std::pmr::get_default_resource(),workers);}
      catch(const Cancelled &){cancelled=true;}
      assert(cancelled);
      checkpoints=0;bool propagated=false;
      try {encode(source,GGML_TYPE_IQ1_S,importance,[&]{
        if(checkpoints.fetch_add(1)>=7)throw std::runtime_error("parallel checkpoint failure");
        return true;
      },std::pmr::get_default_resource(),workers);}
      catch(const std::runtime_error &error){propagated=std::strcmp(error.what(),"parallel checkpoint failure")==0;}
      assert(propagated);
      auto reused=encode(source,GGML_TYPE_IQ1_S,importance,[]{return true;},std::pmr::get_default_resource(),workers);
      assert(serial.payload==reused.payload);
    }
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
            "decode, serial/2/8/16-row-worker identity, drained cancellation/errors, invalid source");
}
