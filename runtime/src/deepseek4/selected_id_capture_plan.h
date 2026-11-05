#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace luce::deepseek4 {
// Explicit actual stager endpoint; never infer it from context capacity or
// selected KV IDs. Owner-thread scope restores prior value on every exit.
inline thread_local int selected_id_capture_query_endpoint=0;
struct SelectedIdCaptureEndpointScope {
    int previous;
    explicit SelectedIdCaptureEndpointScope(int endpoint)
        : previous(selected_id_capture_query_endpoint) {
        selected_id_capture_query_endpoint=endpoint;
    }
    ~SelectedIdCaptureEndpointScope(){selected_id_capture_query_endpoint=previous;}
};
inline int selected_id_capture_window_end(int context_target,int query_endpoint) {
    return query_endpoint>0 ? std::min(context_target,query_endpoint) : context_target;
}
struct SelectedIdCapturePlan { int first=0, rows=0; size_t bytes=0; };
// Capture the 512 queries immediately preceding an absolute context frontier.
// A frontier must fit wholly in this graph: never splice unrelated requests.
inline SelectedIdCapturePlan selected_id_capture_plan(int position,int tokens,int frontier) {
    if(position<0 || tokens<512 || frontier<512 ||
       int64_t(position)+tokens<frontier || position>frontier-512) return {};
    return {frontier-512-position,512,size_t(512)*512*sizeof(int32_t)};
}
}
