#include "deepseek4/deepseek4_cpu_roctx.h"
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>
using namespace luce::common;
static std::vector<std::string> events;
static int push(const char *s) { events.emplace_back(s); return 0; }
static int pop() { events.emplace_back("pop"); return 0; }
static int reject(const char *) { return -1; }
int main() {
    DeepSeek4RoctxCallbacks callbacks{push, pop};
    {
        DeepSeek4CpuRoctxRange disabled("disabled", {}, false, callbacks);
        DeepSeek4CpuRoctxRange missing("missing", {}, true, {push, nullptr});
        DeepSeek4CpuRoctxRange rejected("rejected", {}, true, {reject, pop});
    }
    assert(events.empty());
    try {
        DeepSeek4RoctxPhaseScope phase(InferencePhase::Decode);
        DeepSeek4CpuRoctxRange outer("read", deepseek4_cpu_roctx_metadata(3, 7, 4096, 9), true, callbacks);
        DeepSeek4CpuRoctxRange inner("wait", {}, true, callbacks);
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error &) {}
    assert(events.size() == 4);
    assert(events[0] == "read mode=decode layer_begin=3 expert=7 bytes=4096 work_id=9");
    assert(events[1] == "wait mode=unspecified");
    assert(events[2] == "pop" && events[3] == "pop");
    assert(deepseek4_roctx_current_phase() == InferencePhase::Unspecified);
    events.clear();
    std::string long_name(1000, 'x');
    { DeepSeek4CpuRoctxRange bounded(long_name.c_str(), deepseek4_cpu_roctx_metadata(3, 7, 4096, 9), true, callbacks); }
    assert(events.size() == 2 && events[0].size() == 255 && events[1] == "pop");
}
