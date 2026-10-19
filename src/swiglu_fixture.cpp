#include "ds41/native_formats.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace ds41::native;
template <class T>
void write(const std::filesystem::path &p, const std::vector<T> &v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char *>(v.data()),
          static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f)
    throw std::runtime_error("write failed");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    std::filesystem::path dir(argv[1]);
    std::filesystem::create_directories(dir);
    constexpr std::size_t rows = 7, hidden = 64;
    std::vector<float> routing{0, .125f, .5f, 1, 1.25f, 1.5f, .01f};
    std::vector<std::uint16_t> gate(rows * hidden), up(gate.size());
    unsigned state = 495;
    for (std::size_t i = 0; i < gate.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      gate[i] = float_to_bf16(float(int(state % 4001) - 2000) / 32);
      state = state * 1664525u + 1013904223u;
      up[i] = float_to_bf16(float(int(state % 4001) - 2000) / 32);
    }
    for (std::size_t i = 0; i < hidden; ++i) {
      gate[i] = float_to_bf16(-1);
      up[i] = float_to_bf16(2);
    }
    auto output = reference_swiglu(gate, up, rows, hidden, routing);
    auto q = quantize_activations(output, rows, hidden);
    write(dir / "gate.bf16", gate);
    write(dir / "up.bf16", up);
    write(dir / "routing.f32", routing);
    write(dir / "hidden.bf16", output);
    write(dir / "hidden.fp8", q.values);
    write(dir / "hidden_scales.e8m0", q.scales);
    std::cout << "{\"rows\":7,\"hidden\":64}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
