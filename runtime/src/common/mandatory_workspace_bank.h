#pragma once
#include "pinned_owner_pool.h"
#include "pinned_shared_owner.h"
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
namespace luce::common {
// Subdivision of ONE startup-admitted mandatory inference-workspace promise.
// Not a second quota and not host/cgroup telemetry. Physical allocation
// callbacks, not logical tensor suballocations, own these tickets. A cached
// physical block remains charged until its successful driver free/unmap.
class MandatoryWorkspaceBank {
  public:
    enum class Domain : unsigned {
        Foreground,
        Decode,
        Stager,
        Quality,
        Mtp,
        Recovery,
        Opaque,
        Count
    };
    enum Coverage : unsigned {
        PoolPhysical = 1,
        GraphPhysical = 2,
        StagerPhysical = 4,
        DecodePhysical = 8,
        ReceiptLoans = 16,
        OpaquePlatform = 32,
        Required = 63
    };
    struct Snapshot {
        size_t capacity = 0, used = 0, pending = 0, physical = 0, prepaid = 0, credits = 0;
        size_t peak = 0, orphaned = 0, opaque = 0;
        uint64_t denials = 0, stager_generation = 0;
        unsigned coverage = 0;
        bool paused = false, stopped = false, poisoned = false;
        std::array<size_t, unsigned(Domain::Count)> by_domain{};
    };

  private:
    enum class Kind { Pending, Physical, Prepaid, Permit, Opaque };
    struct State {
        std::mutex mutex;
        Snapshot s;
        uint64_t next_stager = 0;
        size_t stager_children = 0;
        bool stager_ended = false;
        explicit State(size_t capacity) { s.capacity = capacity; }
    };
    static void finish_stager(State &s) noexcept {
        if (s.stager_ended && !s.stager_children) {
            s.s.stager_generation = 0;
            s.stager_ended = false;
        }
    }
    static void refund(State &s, size_t bytes, Domain domain) noexcept {
        s.s.used -= bytes;
        s.s.by_domain[unsigned(domain)] -= bytes;
    }
    struct Booking {
        std::shared_ptr<State> state;
        Kind kind;
        size_t bytes;
        Domain domain;
        uint64_t stager = 0;
        bool armed = false;
        Booking(std::shared_ptr<State> s, Kind k, size_t b, Domain d, uint64_t stage = 0)
            : state(std::move(s)), kind(k), bytes(b), domain(d), stager(stage) {}
        ~Booking() {
            if (!armed)
                return;
            std::lock_guard<std::mutex> lock(state->mutex);
            auto &s = *state;
            if (kind == Kind::Physical || kind == Kind::Opaque) {
                // A forgotten actual-free notification MUST NOT create new
                // credit. Keep the bytes charged and close admission forever.
                s.s.orphaned += bytes;
                s.s.poisoned = true;
                return;
            }
            if (kind == Kind::Permit) {
                s.stager_ended = true;
                finish_stager(s);
                return;
            }
            refund(s, bytes, domain);
            if (kind == Kind::Pending)
                s.s.pending -= bytes;
            else
                s.s.prepaid -= bytes;
            if (stager) {
                --s.stager_children;
                finish_stager(s);
            }
        }
    };
    struct Credit {
        std::shared_ptr<State> state;
        size_t remaining = 0;
        bool armed = false;
        explicit Credit(std::shared_ptr<State> s) : state(std::move(s)) {}
        ~Credit() {
            if (armed) {
                std::lock_guard<std::mutex> lock(state->mutex);
                state->s.credits -= remaining;
            }
        }
    };

  public:
    class Ticket {
        friend class MandatoryWorkspaceBank;
        std::shared_ptr<Booking> p_;
        explicit Ticket(std::shared_ptr<Booking> p) : p_(std::move(p)) {}

      public:
        Ticket() = default;
        Ticket(const Ticket &) = delete;
        Ticket &operator=(const Ticket &) = delete;
        Ticket(Ticket &&) = default;
        Ticket &operator=(Ticket &&) = default;
        explicit operator bool() const noexcept { return bool(p_); }
        size_t bytes() const {
            if (!p_)
                return 0;
            std::lock_guard<std::mutex> lock(p_->state->mutex);
            return p_->bytes;
        }
        void reset() noexcept { p_.reset(); }
        void mark_materialized() noexcept {
            if (!p_)
                return;
            std::lock_guard<std::mutex> lock(p_->state->mutex);
            if (!p_->armed || p_->kind != Kind::Pending) {
                p_->state->s.poisoned = true;
                return;
            }
            p_->state->s.pending -= p_->bytes;
            p_->state->s.physical += p_->bytes;
            p_->kind = Kind::Physical;
        }
    };
    class Receipt {
        friend class MandatoryWorkspaceBank;
        std::shared_ptr<Credit> p_;
        explicit Receipt(std::shared_ptr<Credit> p) : p_(std::move(p)) {}

      public:
        Receipt() = default;
        Receipt(const Receipt &) = delete;
        Receipt &operator=(const Receipt &) = delete;
        Receipt(Receipt &&) = default;
        Receipt &operator=(Receipt &&) = default;
        explicit operator bool() const noexcept { return bool(p_); }
        size_t remaining() const {
            if (!p_)
                return 0;
            std::lock_guard<std::mutex> lock(p_->state->mutex);
            return p_->remaining;
        }
        void reset() noexcept { p_.reset(); }
    };

  private:
    std::shared_ptr<PinnedOwnerPool> pool_;
    std::shared_ptr<State> state_;
    MandatoryWorkspaceBank(std::shared_ptr<PinnedOwnerPool> pool, size_t capacity)
        : pool_(std::move(pool)) {
        if (!pool_ || !capacity)
            throw std::invalid_argument(
                "mandatory workspace needs an admitted capacity and pinned metadata");
        state_ = pinned_shared_owner<State>(pool_, capacity);
    }
    template <class... A> std::shared_ptr<Booking> booking(A &&...a) {
        return pinned_shared_owner<Booking>(pool_, state_, std::forward<A>(a)...);
    }
    bool allowed(State &s, size_t bytes) const noexcept {
        if (s.s.paused || s.s.stopped || s.s.poisoned || bytes > s.s.capacity - s.s.used) {
            ++s.s.denials;
            return false;
        }
        return true;
    }
    static void charge(State &s, size_t bytes, Domain d) {
        s.s.used += bytes;
        s.s.pending += bytes;
        s.s.by_domain[unsigned(d)] += bytes;
        if (s.s.used > s.s.peak)
            s.s.peak = s.s.used;
    }

  public:
    static std::shared_ptr<MandatoryWorkspaceBank>
    create_pinned(std::shared_ptr<PinnedOwnerPool> pool, size_t capacity) {
        auto *r = pool ? pool->resource() : nullptr;
        if (!r)
            throw std::invalid_argument("null mandatory workspace owner");
        void *memory = r->allocate(sizeof(MandatoryWorkspaceBank), alignof(MandatoryWorkspaceBank));
        MandatoryWorkspaceBank *object = nullptr;
        try {
            object = new (memory) MandatoryWorkspaceBank(pool, capacity);
        } catch (...) {
            r->deallocate(memory, sizeof(MandatoryWorkspaceBank), alignof(MandatoryWorkspaceBank));
            throw;
        }
        return std::shared_ptr<MandatoryWorkspaceBank>(object, [pool](auto *p) {
            p->~MandatoryWorkspaceBank();
            pool->resource()->deallocate(p, sizeof(MandatoryWorkspaceBank),
                                         alignof(MandatoryWorkspaceBank));
        });
    }
    // Source instrumentation may report only the coverage it actually wired.
    // Partial observation is useful telemetry, never staging authorization.
    void set_coverage(unsigned bits) {
        if (bits & ~unsigned(Required))
            throw std::invalid_argument("unknown mandatory workspace coverage");
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->s.coverage = bits;
    }
    bool ready_for_staging() const {
        auto s = snapshot();
        return s.coverage == Required && s.opaque && !s.paused && !s.stopped && !s.poisoned;
    }
    const char *staging_block_reason() const {
        auto s = snapshot();
        if (s.poisoned)
            return "mandatory workspace accounting poisoned";
        if (s.stopped)
            return "mandatory workspace bank stopped";
        if (s.paused)
            return "host memory pressure pauses mandatory allocation";
        if (s.coverage != Required)
            return "mandatory workspace allocation coverage incomplete";
        if (!s.opaque)
            return "opaque platform allowance unreserved";
        if (s.stager_generation)
            return "another prefill stager still owns payloads";
        return nullptr;
    }
    void pause(bool value) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->s.paused = value;
    }
    void poison() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->s.poisoned = true;
    }
    void shutdown() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->s.stopped = true;
    }
    // The execution owner must first admit the delta against host/cgroup
    // headroom with competing growth drained. A resize never frees or hides
    // tickets; shrinking waits until the corresponding physical owners retire.
    bool resize_after_admission(size_t capacity, size_t admitted_growth = 0) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto &s = state_->s;
        if (!capacity || s.stopped || s.poisoned || capacity < s.used ||
            (capacity > s.capacity && capacity - s.capacity > admitted_growth))
            return false;
        s.capacity = capacity;
        return true;
    }
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->s;
    }
    Ticket try_acquire(size_t bytes, Domain d) {
        if (!bytes || d >= Domain::Count || (d == Domain::Stager || d == Domain::Opaque))
            throw std::invalid_argument("invalid mandatory physical booking");
        auto p = booking(Kind::Pending, bytes, d);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (!allowed(*state_, bytes))
            return {};
        charge(*state_, bytes, d);
        p->armed = true;
        return Ticket(std::move(p));
    }
    // One private prefill stager, shared by all queued prompts. This permit
    // persists until both its owner and every private payload ticket retire.
    Ticket try_begin_stager() {
        auto p = booking(Kind::Permit, 0, Domain::Stager);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (!allowed(*state_, 0) || state_->s.coverage != Required || !state_->s.opaque ||
            state_->s.stager_generation) {
            ++state_->s.denials;
            return {};
        }
        if (++state_->next_stager == 0) {
            state_->s.poisoned = true;
            return {};
        }
        state_->s.stager_generation = state_->next_stager;
        state_->stager_ended = false;
        p->stager = state_->next_stager;
        p->armed = true;
        return Ticket(std::move(p));
    }
    Ticket try_acquire_stager(const Ticket &permit, size_t bytes) {
        if (!bytes)
            throw std::invalid_argument("empty stager payload");
        auto p = booking(Kind::Pending, bytes, Domain::Stager);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->s.coverage != Required || !state_->s.opaque || !permit.p_ ||
            permit.p_->state != state_ || permit.p_->kind != Kind::Permit || !permit.p_->armed ||
            permit.p_->stager != state_->s.stager_generation || state_->stager_ended ||
            !allowed(*state_, bytes))
            return {};
        p->stager = permit.p_->stager;
        ++state_->stager_children;
        charge(*state_, bytes, Domain::Stager);
        p->armed = true;
        return Ticket(std::move(p));
    }
    // Called only AFTER successful physical free/unmap. Metadata OOM safely
    // loses credit rather than manufacturing an unbacked receipt.
    Receipt retire_after_physical_free(Ticket &&ticket, bool offer_receipt = true) {
        if (!ticket.p_)
            throw std::invalid_argument("empty actual-free ticket");
        std::shared_ptr<Credit> credit;
        if (offer_receipt)
            try {
                credit = pinned_shared_owner<Credit>(pool_, state_);
            } catch (const std::bad_alloc &) {
            }
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            auto &p = *ticket.p_;
            if (p.state != state_ || !p.armed || p.kind != Kind::Physical)
                throw std::logic_error("receipt requires this bank's materialized physical ticket");
            refund(*state_, p.bytes, p.domain);
            state_->s.physical -= p.bytes;
            if (p.stager) {
                --state_->stager_children;
                finish_stager(*state_);
            }
            if (credit) {
                credit->remaining = p.bytes;
                credit->armed = true;
                state_->s.credits += p.bytes;
            }
            p.armed = false;
        }
        ticket.reset();
        return Receipt(std::move(credit));
    }
    // An explicitly source-qualified platform allowance shares this same
    // capacity. It is NOT reported as measured physical/job storage and can
    // NEVER mint trim receipts. Keep it until the owning context is destroyed.
    Ticket try_reserve_opaque(size_t bytes) {
        if (!bytes)
            throw std::invalid_argument("empty opaque platform allowance");
        auto p = booking(Kind::Opaque, bytes, Domain::Opaque);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (!allowed(*state_, bytes))
            return {};
        charge(*state_, bytes, Domain::Opaque);
        state_->s.pending -= bytes;
        state_->s.opaque += bytes;
        p->armed = true;
        return Ticket(std::move(p));
    }
    void retire_opaque_after_context_destroy(Ticket &&ticket) {
        if (!ticket.p_)
            throw std::invalid_argument("empty opaque context ticket");
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            auto &p = *ticket.p_;
            if (p.state != state_ || !p.armed || p.kind != Kind::Opaque)
                throw std::logic_error("not this context's opaque allowance");
            refund(*state_, p.bytes, p.domain);
            state_->s.opaque -= p.bytes;
            p.armed = false;
        }
        ticket.reset();
    }
    Ticket try_consume(Receipt &receipt, size_t bytes, Domain d) {
        if (!bytes || d >= Domain::Count || (d == Domain::Stager || d == Domain::Opaque))
            throw std::invalid_argument("invalid receipt loan");
        auto p = booking(Kind::Prepaid, bytes, d);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->s.coverage != Required || !state_->s.opaque || !receipt.p_ ||
            receipt.p_->state != state_ || bytes > receipt.p_->remaining ||
            !allowed(*state_, bytes))
            return {};
        receipt.p_->remaining -= bytes;
        state_->s.credits -= bytes;
        charge(*state_, bytes, d);
        state_->s.pending -= bytes;
        state_->s.prepaid += bytes;
        p->armed = true;
        return Ticket(std::move(p));
    }
    // The physical callback in a loan phase transfers prepaid bytes to a
    // child BEFORE driver allocation. Global capacity is charged exactly ONCE.
    Ticket try_suballocate(Ticket &prepaid, size_t bytes, Domain d) {
        if (!bytes || d >= Domain::Count)
            throw std::invalid_argument("invalid prepaid child");
        auto p = booking(Kind::Pending, bytes, d);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->s.coverage != Required || !state_->s.opaque || !prepaid.p_ ||
            prepaid.p_->state != state_ || !prepaid.p_->armed ||
            prepaid.p_->kind != Kind::Prepaid || prepaid.p_->domain != d ||
            bytes > prepaid.p_->bytes || !allowed(*state_, 0))
            return {};
        prepaid.p_->bytes -= bytes;
        state_->s.prepaid -= bytes;
        state_->s.pending += bytes;
        p->armed = true;
        return Ticket(std::move(p));
    }
};
} // namespace luce::common
