#include "server/serving_environment.h"
#include <cassert>
#include <map>

struct Config {
    bool serving_environment_resolved = false, ppp_enabled = true;
    bool ppp_rearrange = false, stall_tool_prefix = false, trace_requests = false;
    int ppp_lcp_window = 8, ppp_min_pin_tokens = 512, ppp_max_ephemeral_tokens = 256;
};
int main() {
    std::map<std::string,std::string> env;
    auto lookup = [&](const char *name) -> const char * {
        auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    std::string error;
    Config defaults;
    assert(luce::common::resolve_serving_environment(defaults, lookup, error));
    assert(defaults.serving_environment_resolved && defaults.ppp_enabled && !defaults.trace_requests);
    env = {{"LUCE_PPP","OFF"}, {"LUCE_PPP_REARRANGE","true"},
           {"LUCE_PPP_LCP_WINDOW","16"}, {"LUCE_STALL_TOOL_PREFIX","1"},
           {"DS41_TRACE_REQUESTS","yes"}};
    Config configured;
    assert(luce::common::resolve_serving_environment(configured, lookup, error));
    assert(!configured.ppp_enabled && configured.ppp_rearrange && configured.ppp_lcp_window == 16);
    assert(configured.stall_tool_prefix && configured.trace_requests);
    for (const auto *value : {"0","-1","2junk","","999999999999999999999999"}) {
        env = {{"LUCE_PPP_LCP_WINDOW", value}};
        Config invalid;
        assert(!luce::common::resolve_serving_environment(invalid, lookup, error));
        assert(error.find("LUCE_PPP_LCP_WINDOW") != std::string::npos);
        assert(!invalid.serving_environment_resolved);
    }
    env = {{"LUCE_PPP","anything"}};
    Config invalid;
    assert(!luce::common::resolve_serving_environment(invalid, lookup, error));
}
