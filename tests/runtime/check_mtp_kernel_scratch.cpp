#include "deepseek4/mtp_kernel_scratch_accumulator.h"
#include <cassert>
using namespace luce::common;
int main() {
    auto aggregate = absent_graph_kernel_scratch();
    auto first = absent_graph_kernel_scratch();
    first.transient_charge = 120;
    first.retained_charge = 30;
    first.total_charge = 150;
    first.largest_request = 100;
    auto next = absent_graph_kernel_scratch();
    next.transient_charge = 20;
    next.retained_charge = 80;
    next.total_charge = 100;
    next.largest_request = 60;
    merge_mtp_evaluation_scratch(aggregate, first, "draft");
    merge_mtp_evaluation_scratch(aggregate, next, "projection");
    assert(aggregate.complete && aggregate.transient_charge == 120 &&
           aggregate.retained_charge == 80);
    assert(aggregate.total_charge == 200 && aggregate.largest_request == 100);
    assert(aggregate.total_charge != first.total_charge + next.total_charge);
    merge_mtp_evaluation_scratch(aggregate, absent_graph_kernel_scratch(), "omitted slot");
    assert(aggregate.complete && aggregate.total_charge == 200);
    GraphKernelScratchEstimate incomplete;
    incomplete.unsupported_nodes = 2;
    incomplete.first_unsupported_node = 7;
    incomplete.reason = "persistent cache";
    merge_mtp_evaluation_scratch(aggregate, incomplete, "head");
    assert(!aggregate.complete && aggregate.unsupported_nodes == 2 &&
           aggregate.first_unsupported_node == 7);
    assert(aggregate.reason == "head: persistent cache");
    merge_mtp_evaluation_scratch(aggregate, first, "later valid graph");
    assert(!aggregate.complete && aggregate.reason == "head: persistent cache");
    auto overflow = absent_graph_kernel_scratch();
    first.transient_charge = SIZE_MAX;
    first.retained_charge = 1;
    bool rejected = false;
    try {
        merge_mtp_evaluation_scratch(overflow, first, "overflow");
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    assert(rejected);
}
