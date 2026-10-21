#include "deepseek4/dspark_kernel_defaults.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
using namespace luce::common;
struct Environment {
    std::map<std::string, std::string> values;
    const char * get(const char * name) const {
        const auto it = values.find(name);
        return it == values.end() ? nullptr : it->second.c_str();
    }
    bool apply(bool spec, bool paged, bool qualified = true) {
        return !apply_dspark_grouped_mmid_defaults(spec, paged, qualified,
            [&](const char * name) { return get(name); },
            [&](const char * name, const char * value) { values.emplace(name, value); return 0; });
    }
    const char * rejected() const {
        return ds41_paged_unqualified_kernel_switch([&](const char * name) {
            const char * value = get(name);
            return value && *value && std::strcmp(value, "0") != 0;
        });
    }
};
int main() {
    Environment paged;
    assert(paged.apply(true, true));
    assert(paged.values.empty() && !paged.rejected());
    Environment dense;
    assert(dense.apply(true, false));
    assert(dense.values.at("LUCE_MMID_GROUPED") == "1");
    assert(dense.values.at("LUCE_MMID_GROUPED_TYPES") == "16");
    Environment explicit_bad;
    explicit_bad.values["LUCE_MMID_GROUPED"] = "1";
    assert(explicit_bad.apply(true, true));
    assert(std::strcmp(explicit_bad.rejected(), "LUCE_MMID_GROUPED") == 0);
    Environment disabled;
    disabled.values["LUCE_MMID_GROUPED"] = "0";
    assert(disabled.apply(true, false));
    assert(disabled.values.at("LUCE_MMID_GROUPED") == "0" && !disabled.rejected());
    Environment inactive;
    assert(inactive.apply(false, false) && inactive.values.empty());
    assert(inactive.apply(true, false, false) && inactive.values.empty());
    // The neighboring gfx1151 verifier defaults do not conflict with paged
    // admission. This also guards against broadening the grouped fix to them.
    Environment verifier;
    for (const char * name : {"LUCE_DS4_Q5_VERIFY", "LUCE_DS4_ADAPTIVE_WIDTH", "LUCE_DS4_FUSED_VERIFY",
                             "LUCE_DS4_COMP_PAD_STRIDE", "LUCE_DS4_PINNED_ROLLBACK",
                             "LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "LUCE_DS4_GPU_ARGMAX_VERIFY"})
        verifier.values[name] = "1";
    assert(verifier.apply(true, true) && !verifier.rejected());
    std::puts("PASS paged MTP defaults/admission, dense defaults, explicit rejection and verifier profile");
}
