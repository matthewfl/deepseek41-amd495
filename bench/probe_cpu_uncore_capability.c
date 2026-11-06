// Read-only CPUID probe; no MSR access, kernel module loading or GPU work.
// Bit fields match arch/x86/include/asm/perf_event.h, cpuid_0x80000022_ebx.
#include <cpuid.h>
#include <stdio.h>

int main(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(0x80000022, 0, &a, &b, &c, &d)) {
        fputs("CPUID 0x80000022 unavailable\n", stderr);
        return 2;
    }
    printf("{\"eax\":%u,\"ebx\":%u,\"ecx\":%u,\"edx\":%u,"
           "\"core_counters\":%u,\"df_counters\":%u,\"umc_counters\":%u}\n",
           a, b, c, d, b & 15, (b >> 10) & 63, (b >> 16) & 63);
    return 0;
}
