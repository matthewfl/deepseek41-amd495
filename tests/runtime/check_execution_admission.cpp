#include "common/execution_admission.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
int main() {
    ExecutionAdmission admission;
    int foreground=0, waits=0, guards=0;
    bool draining=false, race=false;
    auto wait=[&] {
        assert(foreground==0); // Waiting under an outer guard would deadlock.
        ++waits;
        draining=false;
    };
    auto guard=[&]() -> std::shared_ptr<void> {
        ++foreground; ++guards;
        return std::shared_ptr<void>(&foreground,[&](void*){--foreground;});
    };
    auto ready=[&] {
        if (race) {race=false;draining=true;return false;}
        return !draining;
    };
    auto outer=admission.acquire(wait,guard,ready);
    assert(foreground==1 && waits==1 && guards==1);
    draining=true; // Kernel pressure arrived during restore, before generate.
    auto nested=admission.acquire(wait,guard,ready);
    assert(nested==outer && foreground==1 && waits==1 && guards==1);
    outer.reset();
    assert(foreground==1);
    nested.reset();
    assert(foreground==0);
    // New work waits without a guard and handles a pressure race after the
    // first acquisition by dropping that guard before retrying.
    race=true;
    auto next=admission.acquire(wait,guard,ready);
    assert(foreground==1 && waits==3 && guards==3);
    next.reset();
    assert(foreground==0);
    bool cancelled=false;
    try {
        admission.acquire([]{throw std::runtime_error("request cancelled");},guard,ready);
    } catch(const std::runtime_error &) {cancelled=true;}
    assert(cancelled && foreground==0);
    std::cout << "PASS nested execution admission and pressure race release-before-wait\n";
}
