#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
// Component-only acceptance for the existing Q8/F16 versus Q8/integer-
// activation dispatch boundary. This is not a full-model quality threshold.
struct ConeErrorMetrics {
    double nmse=0, maxabs=0, refmax=0;
    bool valid=true, exact=true;
    bool within_q8_budget() const {
        return valid && nmse<=2e-4 && maxabs<=0.02*refmax;
    }
};
inline ConeErrorMetrics cone_error_metrics(const std::vector<float>&gold,
                                          const std::vector<float>&actual) {
    ConeErrorMetrics result;
    if(gold.empty()||gold.size()!=actual.size()){result.valid=false;return result;}
    double signal=0,error=0;
    for(size_t i=0;i<gold.size();i++){
        if(!std::isfinite(gold[i])||!std::isfinite(actual[i])){result.valid=false;return result;}
        const double delta=double(actual[i])-gold[i];
        result.exact &= delta==0;error+=delta*delta;signal+=double(gold[i])*gold[i];
        result.maxabs=std::max(result.maxabs,std::abs(delta));
        result.refmax=std::max(result.refmax,std::abs(double(gold[i])));
    }
    result.nmse=signal?error/signal:(error?std::numeric_limits<double>::infinity():0);
    return result;
}
