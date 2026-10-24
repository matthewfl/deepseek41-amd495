#include "deepseek4_roctx.h"
#include <cassert>
#include <stdexcept>
#include <vector>
using namespace luce::common;
static std::vector<int> calls;
static int resume(uint64_t tid) { assert(tid == 0); calls.push_back(1); return 0; }
static int pause(uint64_t tid) { assert(tid == 0); calls.push_back(2); return 0; }
static int failed(uint64_t) { return -1; }
static void early_return() { DeepSeek4ProfilerRegion scope(true, {resume, pause}); }
int main() {
    { DeepSeek4ProfilerRegion disabled(false, {resume, pause}); }
    assert(calls.empty());
    early_return();
    try { DeepSeek4ProfilerRegion scope(true, {resume, pause}); throw std::runtime_error("cancel"); }
    catch (const std::runtime_error &) {}
    assert((calls == std::vector<int>{1,2,1,2}));
    bool rejected = false;
    try { DeepSeek4ProfilerRegion bad(true, {resume, nullptr}); }
    catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { DeepSeek4ProfilerRegion bad(true, {failed, pause}); }
    catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
}
