#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace luce::deepseek4 {
// A counter decrease establishes a new baseline; it is not an observation of
// the newly visible count. The caller still records current for the next delta.
inline uint64_t observed_expert_routes(uint64_t current,uint64_t previous) {
 return current>=previous?current-previous:0;
}
// Same .8 retention as the legacy score, with one layer's observed route mass
// as the denominator. Units are a uniformly scaled route-share EMA (sum<=5),
// so dimensionless quality/load factors and score-ratio hysteresis are intact.
inline double normalized_expert_route_frequency(double previous,uint64_t delta,double observed_routes,bool counter_reset=false) {
 if(!std::isfinite(previous)||previous<0)previous=0;
 previous=std::min(previous,5.0);
 if(counter_reset)return previous;
 if(!(observed_routes>0)||!std::isfinite(observed_routes))return previous;
 const double share=std::clamp(double(delta)/observed_routes,0.0,1.0);
 return std::min(5.0,.8*previous+share);
}
}
