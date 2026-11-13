#include "server/completion_status.h"
#include <cassert>
#include <random>
using namespace luce::common;
int main() {
    // Actual observed request: executor stopped at its effective 7680 cap,
    // despite the client having asked for a larger maximum.
    assert(completion_is_truncated("length",7680,16384,false,false));
    assert(completion_is_truncated("stop",7680,7680,false,false));
    assert(completion_is_truncated("tool_calls",7680,7680,false,false));
    assert(!completion_is_truncated("stop",7680,7680,true,false));
    assert(!completion_is_truncated("stop",7680,7680,false,true));
    assert(!completion_is_truncated("stop",7680,-1,false,false));
    assert(completion_is_truncated("stop",3,99,false,false,true));
    std::mt19937 random(20261113);
    for(int i=0;i<1000;++i) {
        int cap=1+random()%32768;
        for(auto reason:{"stop","tool_calls"}) {
            assert(!completion_is_truncated(reason,cap-1,cap,false,false));
            assert(completion_is_truncated(reason,cap,cap,false,false));
            assert(completion_is_truncated(reason,cap+1,cap,false,false));
            assert(!completion_is_truncated(reason,cap,cap,true,false));
            assert(!completion_is_truncated(reason,cap,cap,false,true));
        }
    }
}
