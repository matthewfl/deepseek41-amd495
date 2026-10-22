#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstdlib>
#define R(x)                                                                                       \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != rocblas_status_success) {                                                         \
            printf("error%d line%d\n", s, __LINE__);                                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
#define H(x)                                                                                       \
    do {                                                                                           \
        if ((x) != hipSuccess)                                                                     \
            return 2;                                                                              \
    } while (0)
int main(int argc, char **argv) {
    bool nn = std::getenv("DS41_ROCBLAS_NN");
    int m = argc > 1 ? atoi(argv[1]) : 32768, n = argc > 2 ? atoi(argv[2]) : 4096,
        k = argc > 3 ? atoi(argv[3]) : 1280;
    std::vector<hip_bfloat16> a(size_t(m) * k), b(size_t(n) * k);
    for (size_t i = 0; i < a.size(); i++)
        a[i] = hip_bfloat16(.1f * sin(float(i % 1024)));
    for (size_t i = 0; i < b.size(); i++)
        b[i] = hip_bfloat16(.1f * cos(float(i % 4096)));
    if (nn) {
        auto old = a;
        for (int z = 0; z < k; z++)
            for (int row = 0; row < m; row++)
                a[size_t(z) * m + row] = old[size_t(row) * k + z];
    }
    void *ad, *bd, *cd;
    H(hipMalloc(&ad, a.size() * 2));
    H(hipMalloc(&bd, b.size() * 2));
    H(hipMalloc(&cd, size_t(m) * n * 2));
    H(hipMemcpy(ad, a.data(), a.size() * 2, hipMemcpyHostToDevice));
    H(hipMemcpy(bd, b.data(), b.size() * 2, hipMemcpyHostToDevice));
    rocblas_handle h;
    R(rocblas_create_handle(&h));
    float alpha = 1, beta = 0;
    int count = 0;
    auto dtype = rocblas_datatype_bf16_r;
#define PARAM                                                                                      \
    h, nn ? rocblas_operation_none : rocblas_operation_transpose, rocblas_operation_none, m, n, k, \
        &alpha, ad, dtype, nn ? m : k, bd, dtype, k, &beta, cd, dtype, m, cd, dtype, m,            \
        rocblas_datatype_f32_r
    R(rocblas_gemm_ex_get_solutions(PARAM, rocblas_gemm_algo_solution_index, 0, nullptr, &count));
    std::vector<int> ids(count);
    R(rocblas_gemm_ex_get_solutions(PARAM, rocblas_gemm_algo_solution_index, 0, ids.data(),
                                    &count));
    printf("shape %d %d %d solutions %d\n", m, n, k, count);
    fflush(stdout);
    ids.insert(ids.begin(), -1);
    if (argc > 4) {
        ids = {-1, atoi(argv[4]), -1, atoi(argv[4]), -1, atoi(argv[4])};
    }
    hipEvent_t s, e;
    H(hipEventCreate(&s));
    H(hipEventCreate(&e));
    double best = 1e9;
    int bi = -1;
    for (int id : ids) {
        auto run = [&] {
            return (rocblas_gemm_ex)(PARAM,
                                     id == -1 ? rocblas_gemm_algo_standard
                                              : rocblas_gemm_algo_solution_index,
                                     id == -1 ? 0 : id, 0);
        };
        if (run() != rocblas_status_success)
            continue;
        for (int warm = 0; warm < 4; warm++)
            R(run());
        H(hipEventRecord(s));
        for (int r = 0; r < 10; r++)
            R(run());
        H(hipEventRecord(e));
        H(hipEventSynchronize(e));
        float ms;
        H(hipEventElapsedTime(&ms, s, e));
        ms /= 10;
        double err = 0, signal = 0;
        for (int t = 0; t < 16; t++) {
            int row = t * 1523 % m, col = t * 71 % n;
            hip_bfloat16 v;
            H(hipMemcpy(&v, (hip_bfloat16 *)cd + size_t(col) * m + row, 2, hipMemcpyDeviceToHost));
            double ref = 0;
            for (int z = 0; z < k; z++)
                ref += float(a[nn ? size_t(z) * m + row : size_t(row) * k + z]) *
                       double(float(b[size_t(col) * k + z]));
            float rounded = float(hip_bfloat16(float(ref)));
            err += (float(v) - rounded) * (float(v) - rounded);
            signal += ref * ref;
        }
        printf("index %d ms %.6f rounded_nmse %.6g\n", id, ms, err / signal);
        fflush(stdout);
        if (ms < best) {
            best = ms;
            bi = id;
        }
    }
    printf("best %d %.6f\n", bi, best);
}
