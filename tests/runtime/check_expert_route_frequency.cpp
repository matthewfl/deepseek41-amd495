#include "deepseek4/expert_route_frequency.h"
#include "deepseek4/expert_promotion_policy.h"
#include <cassert>
#include <cmath>
#include <limits>
#include <random>
#include <cstdio>
using namespace luce::deepseek4;
int main(){
 // Different cohort sizes with the same observed route distribution must be
 // identical at every update, including unequal route counts between layers.
 double small=0,large=0,third=0;
 for(int i=0;i<100;++i){small=normalized_expert_route_frequency(small,12,96);large=normalized_expert_route_frequency(large,3072,24576);third=normalized_expert_route_frequency(third,5,40);assert(small==large&&small==third);}
 assert(normalized_expert_route_frequency(small,0,0)==small);
 assert(observed_expert_routes(10,100)==0);assert(observed_expert_routes(12,10)==2);assert(observed_expert_routes(12,12)==0);
 // A journal reset does not fabricate a new cohort or decay the EMA.
 const auto reset=observed_expert_routes(10,100);assert(normalized_expert_route_frequency(small,reset,double(reset))==small);
 // One reset among otherwise increasing counters invalidates the whole layer
 // cohort. Baselines advance, but partial old/new-epoch counts do not retrain it.
 assert(normalized_expert_route_frequency(small,10,20,true)==small);
 const double observed_zero=normalized_expert_route_frequency(small,0,96);
 assert(observed_zero==.8*small);
 double wide_total=double(UINT64_MAX)+double(UINT64_MAX);
 assert(normalized_expert_route_frequency(0,UINT64_MAX,wide_total)==.5);
 // Source-derived 4096-row prefill vs16-row decode example, not recorded
 // application windows. New decode evidence reverses the normalized rank.
 double normalized[2]{},raw[2]{};
 for(int i=0;i<16;++i){normalized[0]=normalized_expert_route_frequency(normalized[0],23040,24576);normalized[1]=normalized_expert_route_frequency(normalized[1],1536,24576);raw[0]=.8*raw[0]+23040;raw[1]=.8*raw[1]+1536;}
 for(int i=0;i<8;++i){normalized[0]=normalized_expert_route_frequency(normalized[0],6,96);normalized[1]=normalized_expert_route_frequency(normalized[1],90,96);raw[0]=.8*raw[0]+6;raw[1]=.8*raw[1]+90;}
 assert(normalized[1]>normalized[0]*1.2);assert(raw[0]>raw[1]);
 // The existing dimensionless error/load score is unchanged; a common rank
 // unit conversion preserves cross-layer score ratios and replacement order.
 ExpertPromotionEvidence evidence;ExpertPromotionReferences refs;refs.error=.2;refs.load_ns=100;evidence.observe_error(3,3,.4);evidence.loaded(50,1000);
 auto a=expert_promotion_score(small,3,evidence,refs),b=expert_promotion_score(large,3,evidence,refs);assert(a==b);
 std::mt19937_64 rng(495);double f=0;
 for(int i=0;i<100000;++i){uint64_t total=1+rng()%1000000,delta=rng()%(total+1);f=normalized_expert_route_frequency(f,delta,double(total));assert(std::isfinite(f)&&f>=0&&f<=5);}
 assert(normalized_expert_route_frequency(std::numeric_limits<double>::infinity(),0,0)==0);
 assert(normalized_expert_route_frequency(-1,0,0)==0);
 assert(normalized_expert_route_frequency(5,UINT64_MAX,double(UINT64_MAX))==5);
 std::puts("PASS normalized route-share cohort/layer scale invariance, adaptation, empty/reset windows, bounded scores and unchanged quality/load factors");
}
