// Model-free check of the compact gate/up fusion against the original three
// kernels. Independently owned gate/up matrices, masking and all decode widths.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_mixed_ffn.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace {
void check(hipError_t result) {
    if (result != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(result)); std::abort(); }
}
template<class T> T *upload(const std::vector<T> &host) {
    T *device = nullptr;
    check(hipMalloc(&device, host.size() * sizeof(T)));
    check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}
void test(int dim, int inter, int tokens, bool mixed) {
    constexpr int experts = 6;
    const int routes = experts * tokens;
    std::mt19937 random(495 + tokens);
    std::vector<void *> allocations;
    std::vector<uint64_t> pointers(experts * 6);
    for (int projection = 0; projection < 2; ++projection) for (int expert = 0; expert < experts; ++expert) {
        std::vector<uint8_t> weight(size_t(dim) * inter / 256 * sizeof(block_iq2_xxs));
        for (auto &value : weight) value = uint8_t(random());
        const auto scale = __float2half(.002f);
        for (size_t offset = 0; offset < weight.size(); offset += sizeof(block_iq2_xxs))
            std::memcpy(weight.data() + offset, &scale, 2);
        auto *device = upload(weight);
        allocations.push_back(device);
        pointers[projection * experts + expert] = reinterpret_cast<uint64_t>(device);
    }
    std::vector<uint8_t> formats(experts, 16);
    if (mixed) for (int e = 0; e < experts; e += 2) formats[e] = 4;
    std::vector<int32_t> ids(routes);
    for (int r = 0; r < routes; ++r) ids[r] = (r + r / experts) % experts;
    if (mixed) ids.back() = experts; // Invalid IDs must be zeroed by both activation paths.
    const int input_rows = tokens == 1 ? 1 : routes;
    std::vector<float> input(size_t(input_rows) * dim);
    for (auto &value : input) value = (int(random() % 2001) - 1000) * .0005f;
    auto *dp = upload(pointers); auto *df = upload(formats); auto *di = upload(ids); auto *dx = upload(input);
    block_q8_1 *quantized = nullptr;
    float *gate = nullptr, *up = nullptr, *reference = nullptr, *fused = nullptr;
    check(hipMalloc(&quantized, size_t(input_rows) * dim / 32 * sizeof(block_q8_1)));
    for (auto **p : {&gate, &up, &reference, &fused}) check(hipMalloc(p, size_t(routes) * inter * sizeof(float)));
    ds41_iq1::quantize_rows<<<dim3((dim + 127) / 128, input_rows), 128>>>(dx, quantized, dim, input_rows, dim);
    ds41_iq1::route_gemv<16><<<dim3((inter + 3) / 4, routes), 128>>>(dp, df, di, quantized, gate, dim, inter, routes, input_rows, experts, inter);
    ds41_iq1::route_gemv<16><<<dim3((inter + 3) / 4, routes), 128>>>(dp + experts, df, di, quantized, up, dim, inter, routes, input_rows, experts, inter);
    ds41_mixed::cold_glu<<<(routes * inter + 255) / 256, 256>>>(gate, up, reference, df, di, nullptr, inter, routes, experts, 10.f);
    ds41_mixed::compact_gate_up<<<dim3((inter + 3) / 4, routes), 128>>>(dp, df, di, quantized, fused, dim, inter, routes, input_rows, experts, 10.f);
    check(hipGetLastError());
    std::vector<float> a(size_t(routes) * inter), b(a.size());
    check(hipMemcpy(a.data(), reference, a.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), fused, b.size() * sizeof(float), hipMemcpyDeviceToHost));
    assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    for (float value : b) assert(std::isfinite(value));
    std::printf("compact_gate_up dim=%d inter=%d tokens=%d mixed=%d exact=1\n", dim, inter, tokens, mixed);
    for (void *p : {static_cast<void *>(dp), static_cast<void *>(df), static_cast<void *>(di), static_cast<void *>(dx),
                   static_cast<void *>(quantized), static_cast<void *>(gate), static_cast<void *>(up),
                   static_cast<void *>(reference), static_cast<void *>(fused)}) check(hipFree(p));
    for (void *p : allocations) check(hipFree(p));
}
}
int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    for (int tokens : {1, 2, 3, 4, 5}) for (bool mixed : {false, true}) test(5120, 2304, tokens, mixed);
    test(256, 256, 1, false);
    test(768, 512, 5, true);
}
