#include "deepseek4/ffn_route_capture.h"
#include <cassert>
#include <limits>
#include <unistd.h>
using namespace luce::deepseek4::ffn_route_diagnostic;
Json route(int id, double weight = 1, int format = 16) {
    return {{"id",id},{"weight",weight},{"format",format}};
}
template<class F> void rejects(F fn) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    assert(threw);
}
int main() {
    const Json rows = Json::array({Json::array({route(1,.5),route(2,0),route(-1),route(9),route(1,.2)}),
                                   Json::array({route(1,-.1),route(3,1,4)})});
    const auto s = summarize(rows,4,100);
    assert(s["active_slots"]==4 && s["invalid_id_slots"]==2 && s["zero_weight_slots"]==1);
    assert(s["duplicate_slots_within_token"]==1 && s["unique_experts"]==2);
    assert(s["experts_by_token_multiplicity"]==Json::array({0,1,1}));
    assert(s["potential_weight_reads_saved"]==2);
    assert(s["compact_active_slots"]==3 && s["compact_unique_experts"]==1);
    assert(s["q2_payload_bytes_without_reuse"]==300 && s["q2_payload_bytes_with_perfect_reuse"]==100);
    assert(s["q2_potential_payload_bytes_saved"]==200);
    const auto oversized = summarize(Json::parse(R"([[{"id":4294967297,"weight":1}]])"),4,84);
    assert(oversized["invalid_id_slots"]==1 && oversized["active_slots"]==0);
    const auto three = summarize(Json::array({Json::array({route(2)}),Json::array({route(2)}),Json::array({route(2)})}),4,84);
    assert(three["experts_by_token_multiplicity"]==Json::array({0,0,0,1}));
    assert(three["q2_potential_payload_bytes_saved"]==168);
    const auto disjoint = summarize(Json::array({Json::array({route(0)}),Json::array({route(1)}),Json::array({route(2)})}),4,84);
    assert(disjoint["potential_weight_reads_saved"]==0);
    rejects([]{ summarize(Json::array(),4,84); });
    rejects([]{ summarize(Json::array({Json::array({route(0)})}),0,84); });
    rejects([]{ summarize(Json::array({Json::array({{{"id",1.5},{"weight",1}}})}),4,84); });
    rejects([]{ summarize(Json::array({Json::array({{{"id",1},{"weight","bad"}}})}),4,84); });
    for (double bad : {std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
        rejects([&]{ summarize(Json::array({Json::array({route(0,bad)})}),4,84); });

    char pattern[] = "/tmp/ds41-ffn-route-capture-XXXXXX";
    const char *created = mkdtemp(pattern); assert(created);
    const std::filesystem::path directory(created);
    setenv("LUCE_DS41_FFN_ROUTE_CAPTURE_DIR",created,1);
    { std::ofstream arm(directory/"arm"); arm << "{\"test\":true}"; }
    const int64_t positions[]{65536,65537}; const int32_t slots[]{0,0};
    { Capture disabled(false,positions,slots,2); assert(!disabled.active()); }
    assert(std::filesystem::exists(directory/"arm"));
    { Capture single(true,positions,slots,1); assert(!single.active()); }
    Capture capture(true,positions,slots,2); assert(capture.active());
    assert(!std::filesystem::exists(directory/"arm") && std::filesystem::exists(directory/"claimed"));
    { Capture second(true,positions,slots,2); assert(!second.active()); }
    capture.finish(Json::array({{{"layer",0},{"summary",s}}}));
    assert(!capture.active());
    Json metadata, histogram;
    { std::ifstream file(directory/"metadata.json"); file >> metadata; }
    { std::ifstream file(directory/"histogram.json"); file >> histogram; }
    assert(metadata["success"]==true && metadata["q"]==2 && metadata["provenance"]["test"]==true);
    assert(histogram["q2_potential_payload_bytes_saved"]==200);
    assert(histogram["experts_by_token_multiplicity"]==Json::array({0,1,1}));
    assert(histogram["q2_weight_only_speedup_bound"]==3.);
    assert(std::filesystem::exists(directory/"routes.json"));
    unsetenv("LUCE_DS41_FFN_ROUTE_CAPTURE_DIR");
    std::filesystem::remove_all(directory);
}
