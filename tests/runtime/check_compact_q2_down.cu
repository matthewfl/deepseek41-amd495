// Model-free exact check of shared-Q8 four-row Q2_K routed projections.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_iq1_projection.cuh"
#include <cassert>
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
void test(int columns, int rows, int tokens, bool mixed, bool weighted) {
    constexpr int experts = 6;
    const int routes = 6 * tokens, input_rows = tokens == 1 ? 1 : routes, stride = rows + 3;
    std::mt19937 random(495 + tokens + rows);
    std::vector<void *> allocations;
    std::vector<uintptr_t> pointers(experts);
    for (int e = 0; e < experts; ++e) {
        std::vector<block_q2_K> weights(size_t(columns / 256) * rows);
        for (auto &block : weights) {
            for (auto &v : block.qs) v = uint8_t(random());
            for (auto &v : block.scales) v = uint8_t(random());
            block.dm = make_half2((random() % 16 + 1) * .0001f, (random() % 16 + 1) * .0001f);
        }
        auto *device = upload(weights); allocations.push_back(device);
        pointers[e] = reinterpret_cast<uintptr_t>(device);
    }
    std::vector<uint8_t> formats(experts, 16);
    if (mixed) { formats[0] = 4; formats[2] = 4; }
    std::vector<int32_t> ids(routes);
    std::vector<float> routing(routes);
    for (int r = 0; r < routes; ++r) { ids[r] = r % experts; routing[r] = (r % 7 - 3) * .1f; }
    if (mixed) { ids[routes - 1] = experts; ids[routes - 2] = -1; }
    std::vector<block_q8_1> input(size_t(input_rows) * columns / 32);
    for (auto &block : input) {
        for (auto &v : block.qs) v = int(random() % 256) - 128;
        block.ds = make_half2((random() % 16 + 1) * .001f, 0.f);
    }
    std::vector<float> initial(size_t(routes) * stride, -123.f);
    auto *dp = upload(pointers); auto *df = upload(formats); auto *di = upload(ids);
    auto *dx = upload(input); auto *dr = upload(routing);
    auto *reference = upload(initial), *candidate = upload(initial);
    ds41_iq1::route_gemv<10,16><<<dim3((rows + 3) / 4, routes),128>>>(dp,df,di,dx,reference,
        columns,rows,routes,input_rows,experts,stride,weighted ? dr : nullptr);
    ds41_iq1::route_q2_k_four_rows<16><<<dim3((rows + 15) / 16,routes),128>>>(dp,df,di,dx,candidate,
        columns,rows,routes,input_rows,experts,stride,weighted ? dr : nullptr);
    check(hipGetLastError());
    std::vector<float> a(initial.size()), b(initial.size());
    check(hipMemcpy(a.data(),reference,a.size()*4,hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(),candidate,b.size()*4,hipMemcpyDeviceToHost));
    assert(std::memcmp(a.data(),b.data(),a.size()*4)==0);
    std::printf("q2_down columns=%d rows=%d tokens=%d mixed=%d weighted=%d exact=1\n",columns,rows,tokens,mixed,weighted);
    for (void *p : {static_cast<void *>(dp),static_cast<void *>(df),static_cast<void *>(di),
         static_cast<void *>(dx),static_cast<void *>(dr),static_cast<void *>(reference),static_cast<void *>(candidate)}) check(hipFree(p));
    for (void *p : allocations) check(hipFree(p));
}
}
int main() {
    int count=0; if (hipGetDeviceCount(&count)!=hipSuccess || !count) return 77;
    for (int tokens : {1,2,3,5}) for (bool mixed : {false,true}) for (bool weighted : {false,true})
        test(2304,5120,tokens,mixed,weighted);
    test(256,259,1,true,true);
    test(768,515,3,false,false);
}
