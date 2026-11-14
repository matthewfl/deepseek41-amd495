#pragma once
#include <algorithm>
#include <chrono>
#include <deque>
#include <stdexcept>

namespace luce::common {
// Scheduler-owned request wait state. A busy admission retains its request but
// does not own the head of the incoming queue. A due request gets one attempt
// before going to the back; device/storage ownership remains elsewhere.
template<class Job> class AdmissionRetryQueue {
public:
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    void defer(Job *job,Time retry_at) {
        if(!job || std::any_of(entries_.begin(),entries_.end(),
            [job](const auto &entry){return entry.job==job;}))
            throw std::logic_error("duplicate or empty deferred admission");
        entries_.push_back({job,retry_at});
    }
    Job *pop_ready(Time now) {
        const auto at=std::find_if(entries_.begin(),entries_.end(),
            [now](const auto &entry){return entry.retry_at<=now;});
        if(at==entries_.end())return nullptr;
        Job *job=at->job;entries_.erase(at);return job;
    }
    void resources_changed() {for(auto &entry:entries_)entry.retry_at={};}
    bool empty() const {return entries_.empty();}
    size_t size() const {return entries_.size();}
    template<class Finish> void drain(Finish finish) {
        while(!entries_.empty()) {
            Job *job=entries_.front().job;entries_.pop_front();finish(job);
        }
    }
private:
    struct Entry {Job *job;Time retry_at;};
    std::deque<Entry> entries_;
};
}
