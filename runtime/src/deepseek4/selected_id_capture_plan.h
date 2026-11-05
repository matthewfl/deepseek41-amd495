#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace luce::deepseek4 {
struct SelectedIdCapturePlan { int first=0, rows=0; size_t bytes=0; };
// Capture the 512 queries immediately preceding an absolute context frontier.
// A frontier must fit wholly in this graph: never splice unrelated requests.
inline SelectedIdCapturePlan selected_id_capture_plan(int position,int tokens,int frontier) {
    if(position<0 || tokens<512 || frontier<512 ||
       int64_t(position)+tokens<frontier || position>frontier-512) return {};
    return {frontier-512-position,512,size_t(512)*512*sizeof(int32_t)};
}
}
