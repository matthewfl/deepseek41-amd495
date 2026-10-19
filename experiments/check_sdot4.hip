// Standalone instruction capability/correctness probe. No runtime dispatch.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(1);
    }
}
__global__ void dot(const unsigned* a, const unsigned* b, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __builtin_amdgcn_sudot4(true, a[i], true, b[i], 0, false);
}
int main() {
    constexpr int n = 65536;
    std::vector<unsigned> a(n), b(n);
    std::vector<int> expected(n), actual(n);
    unsigned state = 4950418;
    for (int i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        a[i] = state;
        state = state * 1664525u + 1013904223u;
        b[i] = state;
        for (int j = 0; j < 4; ++j) {
            int x = int((a[i] >> (8*j)) & 255);
            int y = int((b[i] >> (8*j)) & 255);
            expected[i] += (x < 128 ? x : x-256) * (y < 128 ? y : y-256);
        }
    }
    unsigned *da, *db;
    int* dout;
    check(hipMalloc(&da, n*sizeof(unsigned)));
    check(hipMalloc(&db, n*sizeof(unsigned)));
    check(hipMalloc(&dout, n*sizeof(int)));
    check(hipMemcpy(da, a.data(), n*sizeof(unsigned), hipMemcpyHostToDevice));
    check(hipMemcpy(db, b.data(), n*sizeof(unsigned), hipMemcpyHostToDevice));
    dot<<<(n+127)/128,128>>>(da, db, dout, n);
    check(hipGetLastError());
    check(hipMemcpy(actual.data(), dout, n*sizeof(int), hipMemcpyDeviceToHost));
    int differences = 0;
    for (int i = 0; i < n; ++i) differences += actual[i] != expected[i];
    check(hipFree(da)); check(hipFree(db)); check(hipFree(dout));
    std::printf("{\"status\":\"%s\",\"dots\":%d,\"differences\":%d,"
                "\"scope\":\"signed int8 dot4 instruction only; no projection timing\"}\n",
                differences ? "FAIL" : "PASS", n, differences);
    return differences ? 1 : 0;
}
