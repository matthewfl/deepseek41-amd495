#pragma once
#include "mandatory_workspace_bank.h"
#include "pinned_graph_metadata.h"
#include "fixed_signature_resource.h"
#include "ggml-cuda/eager-replay-limits.h"
#include "ggml-cuda-workspace.h"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <memory>
#include <stdexcept>
namespace luce::common {
// A subdivision of an EXISTING separately admitted quota, never another bank
// charge. Every physical child retains the original lease through actual free.
class AdmittedPrivateWorkspace final : public ggml_cuda_workspace_provider {
    struct State {
        std::mutex mutex;
        std::shared_ptr<void> admission;
        size_t cap = 0, booked = 0, physical = 0, device_physical = 0, non_device = 0, peak = 0;
        bool poisoned = false;
        std::shared_ptr<State> orphan_keepalive, host_keepalive;
        State(std::shared_ptr<void> owner, size_t bytes)
            : admission(std::move(owner)), cap(bytes) {}
    };
    std::shared_ptr<State> state_;
    std::shared_ptr<PinnedOwnerPool> metadata_pool_;
    struct Reservation final : ggml_cuda_workspace_reservation {
        bool allows_locked_host_mapping() const noexcept override { return true; }
        std::shared_ptr<State> s;
        size_t bytes;
        bool armed = false, materialized = false, device_charged = false, host = false;
        Reservation(std::shared_ptr<State> state, size_t b, bool h)
            : s(std::move(state)), bytes(b), host(h) {}
        ~Reservation() override {
            if (!armed)
                return;
            std::lock_guard<std::mutex> lock(s->mutex);
            if (materialized) {
                s->poisoned = true;
                s->orphan_keepalive = s;
                return;
            }
            s->booked -= bytes;
        }
        void mark_materialized() noexcept override { mark_materialized_device(true); }
        void mark_materialized_device(bool charged) noexcept override {
            std::lock_guard<std::mutex> lock(s->mutex);
            if (!armed || materialized) {
                s->poisoned = true;
                return;
            }
            materialized = true;
            device_charged = charged && !host;
            if (host && charged)
                s->poisoned = true;
            s->physical += bytes;
            if (device_charged)
                s->device_physical += bytes;
        }
        void retire_after_physical_free() noexcept override {
            std::lock_guard<std::mutex> lock(s->mutex);
            if (!armed || !materialized) {
                s->poisoned = true;
                return;
            }
            s->booked -= bytes;
            s->physical -= bytes;
            if (device_charged)
                s->device_physical -= bytes;
            armed = false;
        }
    };

  public:
    struct Snapshot {
        size_t cap, booked, physical, device_physical, non_device, peak;
        bool poisoned;
    };
    AdmittedPrivateWorkspace(std::shared_ptr<void> owner, size_t bytes,
                             std::shared_ptr<PinnedOwnerPool> pool = {})
        : metadata_pool_(std::move(pool)) {
        if (!owner || !bytes)
            throw std::invalid_argument(
                "private workspace needs a real admitted owner and capacity");
        state_ = metadata_pool_
                     ? pinned_shared_owner<State>(metadata_pool_, std::move(owner), bytes)
                     : std::make_shared<State>(std::move(owner), bytes);
    }
    std::shared_ptr<void> metadata_owner() const override { return metadata_pool_; }
    std::pmr::memory_resource *metadata_resource() const override {
        return metadata_pool_ ? metadata_pool_->resource() : nullptr;
    }
    std::unique_ptr<ggml_cuda_workspace_reservation>
    reserve(size_t bytes, ggml_cuda_workspace_kind kind) override {
        const bool host = kind == ggml_cuda_workspace_kind::HostGraphBuffer;
        if (kind != ggml_cuda_workspace_kind::GraphBuffer && !host)
            throw std::logic_error("private quota cannot exempt shared backend pool");
        auto p = std::unique_ptr<Reservation>(new (metadata_pool_, metadata_resource())
                                                  Reservation(state_, bytes, host));
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->poisoned || state_->non_device > state_->cap - state_->booked ||
            bytes > state_->cap - state_->booked - state_->non_device)
            return {};
        state_->booked += bytes;
        state_->peak = std::max(state_->peak, state_->booked);
        p->armed = true;
        return p;
    }
    bool update_non_device_reserved(size_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->poisoned || bytes > state_->cap - state_->booked)
            return false;
        state_->non_device = bytes;
        // Host metadata has no driver Reservation. Keep its admission alive
        // until the actual owner reports physical host retirement (zero).
        if (bytes)
            state_->host_keepalive = state_;
        else
            state_->host_keepalive.reset();
        return true;
    }
    static bool host_accounting(void *self, size_t bytes) noexcept {
        return static_cast<AdmittedPrivateWorkspace *>(self)->update_non_device_reserved(bytes);
    }
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return {state_->cap,        state_->booked, state_->physical, state_->device_physical,
                state_->non_device, state_->peak,   state_->poisoned};
    }
};
// A fixed logical subdivision of the startup mandatory promise. Never mark
// this ticket physical or mint a trim receipt. Private child owners retain it.
class MandatoryPrivatePhase final {
    std::shared_ptr<MandatoryWorkspaceBank> bank_;
    MandatoryWorkspaceBank::Ticket reservation_;

  public:
    MandatoryPrivatePhase(std::shared_ptr<MandatoryWorkspaceBank> bank,
                          MandatoryWorkspaceBank::Ticket reservation)
        : bank_(std::move(bank)), reservation_(std::move(reservation)) {}
    static std::shared_ptr<void> try_acquire(const std::shared_ptr<MandatoryWorkspaceBank> &bank,
                                             size_t bytes,
                                             const std::shared_ptr<PinnedOwnerPool> &pool) {
        if (!bank || !pool || !bytes)
            throw std::invalid_argument("private phase requires admitted bank and pinned metadata");
        auto ticket = bank->try_acquire(bytes, MandatoryWorkspaceBank::Domain::Quality);
        if (!ticket)
            return {};
        return pinned_shared_owner<MandatoryPrivatePhase>(pool, bank, std::move(ticket));
    }
};
class MandatoryWorkspaceCudaProvider final : public ggml_cuda_workspace_provider,
    public std::enable_shared_from_this<MandatoryWorkspaceCudaProvider> {
  public:
    using Bank = MandatoryWorkspaceBank;
    using Domain = Bank::Domain;

  private:
    std::shared_ptr<Bank> bank_;
    Bank::Ticket opaque_;
    const size_t ordinary_opaque_bytes_, replay_opaque_bytes_;
    std::shared_ptr<PinnedOwnerPool> metadata_pool_;
    std::shared_ptr<PinnedGraphMetadata> replay_signature_payload_;
    std::shared_ptr<FixedSignatureResource> replay_signature_resource_;
    mutable std::mutex replay_mutex_;
    bool replay_opaque_live_=false;
    struct ReplayOpaquePermit {
        std::shared_ptr<MandatoryWorkspaceCudaProvider> owner;
        explicit ReplayOpaquePermit(std::shared_ptr<MandatoryWorkspaceCudaProvider> p):owner(std::move(p)){}
        ~ReplayOpaquePermit(){std::lock_guard<std::mutex> lock(owner->replay_mutex_);owner->replay_opaque_live_=false;}
    };
    struct Context {
        MandatoryWorkspaceCudaProvider *owner;
        Domain domain;
        Bank::Ticket *prepaid = nullptr, *stager = nullptr;
        std::shared_ptr<AdmittedPrivateWorkspace> private_quota;
    };
    inline static thread_local Context *current_ = nullptr;
    struct Reservation final : ggml_cuda_workspace_reservation {
        bool allows_locked_host_mapping() const noexcept override { return true; }
        std::shared_ptr<Bank> bank;
        Bank::Ticket ticket;
        Reservation(std::shared_ptr<Bank> b, Bank::Ticket t)
            : bank(std::move(b)), ticket(std::move(t)) {}
        void mark_materialized() noexcept override { ticket.mark_materialized(); }
        void retire_after_physical_free() noexcept override {
            try {
                bank->retire_after_physical_free(std::move(ticket), false);
            } catch (...) {
                bank->poison();
            }
        }
    };

    void report_denial(size_t bytes, ggml_cuda_workspace_kind kind) const noexcept {
        const auto state = bank_->snapshot();
        std::fprintf(stderr, "[ds41-workspace] reservation denied: bytes=%zu kind=%u "
                             "used=%zu capacity=%zu physical=%zu pending=%zu "
                             "paused=%d stopped=%d poisoned=%d\n",
                     bytes, unsigned(kind), state.used, state.capacity, state.physical,
                     state.pending, int(state.paused), int(state.stopped), int(state.poisoned));
    }

  public:
    // 1GiB is a conservative RESERVED platform bound inside the startup promise,
    //  not measured private physical memory and NEVER an actual-free receipt.
    MandatoryWorkspaceCudaProvider(std::shared_ptr<Bank> bank, size_t opaque_bytes,
                                   std::shared_ptr<PinnedOwnerPool> pool = {}, size_t replay_bytes = 0)
        : bank_(std::move(bank)), ordinary_opaque_bytes_(opaque_bytes),
          replay_opaque_bytes_(replay_bytes), metadata_pool_(std::move(pool)) {
        if (!bank_ || !opaque_bytes)
            throw std::invalid_argument("workspace provider requires platform allowance");
        if (replay_bytes > SIZE_MAX - opaque_bytes)
            throw std::overflow_error("workspace opaque allowance overflow");
        // One atomic booking, two disjoint quotas. Replay never borrows the
        // ordinary platform bound, and construction cannot orphan a half-booking.
        opaque_ = bank_->try_reserve_opaque(opaque_bytes + replay_bytes);
        if (!opaque_)
            throw std::bad_alloc();
        // Only a full backend capture quota can authorize GraphExec creation.
        // Smaller opaque-accounting fixtures do not materialize a signature slab.
        if(replay_bytes>=ggml_cuda_eager_opaque_admission_bytes) try {
            if(!metadata_pool_)throw std::invalid_argument("replay signature slab requires admitted metadata owner");
            const size_t bytes=ggml_cuda_eager_max_signature_bytes;
            auto ticket=reserve(bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
            if(!ticket)throw std::bad_alloc();
            replay_signature_payload_=PinnedGraphMetadata::create(metadata_pool_,bytes,std::move(ticket));
            replay_signature_resource_=pinned_shared_owner<FixedSignatureResource>(metadata_pool_,
                replay_signature_payload_->data(),replay_signature_payload_->size());
        } catch(...) {
            replay_signature_resource_.reset();replay_signature_payload_.reset();
            bank_->retire_opaque_after_context_destroy(std::move(opaque_));throw;
        }
    }
    std::pmr::memory_resource *eager_replay_signature_resource()const override {
        return replay_signature_resource_.get();
    }
    size_t eager_replay_signature_bytes()const noexcept {
        return replay_signature_payload_?replay_signature_payload_->size():0;
    }
    std::shared_ptr<void> metadata_owner() const override { return metadata_pool_; }
    std::pmr::memory_resource *metadata_resource() const override {
        return metadata_pool_ ? metadata_pool_->resource() : nullptr;
    }
    size_t ordinary_opaque_bytes() const noexcept { return ordinary_opaque_bytes_; }
    size_t replay_opaque_bytes() const noexcept { return replay_opaque_bytes_; }
    size_t total_opaque_bytes() const noexcept { return ordinary_opaque_bytes_ + replay_opaque_bytes_; }
    bool eager_replay_opaque_live() const override {
        std::lock_guard<std::mutex> lock(replay_mutex_);return replay_opaque_live_;
    }
    std::shared_ptr<const void> acquire_eager_replay_opaque(size_t bytes) override {
        constexpr size_t cap=size_t(256)<<20;
        std::lock_guard<std::mutex> lock(replay_mutex_);
        if(!bytes || bytes>cap || !opaque_ || bytes>replay_opaque_bytes_ || replay_opaque_live_ || bank_->snapshot().poisoned)
            return {};
        // Allocation is metadata-only. The permit uses only the separately
        // priced replay quota within opaque_, never
        // invokes try_acquire and never raises the existing bank capacity.
        auto permit=pinned_shared_owner<ReplayOpaquePermit>(metadata_pool_,shared_from_this());
        replay_opaque_live_=true;
        return permit;
    }
    class Scope {
        Context context_;
        Context *previous_;

      public:
        Scope(MandatoryWorkspaceCudaProvider &owner, Domain domain,
              std::shared_ptr<AdmittedPrivateWorkspace> separate = {},
              Bank::Ticket *prepaid = nullptr, Bank::Ticket *stager = nullptr)
            : context_{&owner, domain, prepaid, stager, std::move(separate)}, previous_(current_) {
            current_ = &context_;
        }
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        ~Scope() { current_ = previous_; }
    };
    std::unique_ptr<ggml_cuda_workspace_reservation>
    reserve(size_t bytes, ggml_cuda_workspace_kind kind) override {
        const auto admission = bank_->snapshot();
        if (admission.paused || admission.stopped || admission.poisoned) {
            report_denial(bytes, kind);
            return {};
        }
        auto *c = current_ && current_->owner == this ? current_ : nullptr;
        if ((kind == ggml_cuda_workspace_kind::GraphBuffer ||
             kind == ggml_cuda_workspace_kind::HostGraphBuffer) &&
            c && c->private_quota)
            return c->private_quota->reserve(bytes, kind);
        // Shared cached scratch has no request/private owner and can outlive a
        // stager or quality phase. Charge its physical lifetime as Decode.
        const Domain domain = (kind == ggml_cuda_workspace_kind::PoolPhysical ||
                               kind == ggml_cuda_workspace_kind::HostPhysical)
                                  ? Domain::Decode
                              : c ? c->domain
                                  : Domain::Foreground;
        Bank::Ticket ticket;
        if ((kind == ggml_cuda_workspace_kind::GraphBuffer ||
             kind == ggml_cuda_workspace_kind::HostGraphBuffer) &&
            c && c->prepaid)
            ticket = bank_->try_suballocate(*c->prepaid, bytes, domain);
        else if (domain == Domain::Stager && c && c->stager)
            ticket = bank_->try_acquire_stager(*c->stager, bytes);
        else
            ticket = bank_->try_acquire(bytes, domain);
        if (!ticket) {
            report_denial(bytes, kind);
            return {};
        }
        return std::unique_ptr<Reservation>(new (metadata_pool_, metadata_resource())
                                                Reservation(bank_, std::move(ticket)));
    }
    std::shared_ptr<Bank> bank() const noexcept { return bank_; }
    bool validate_opaque_residual(size_t positive_unclassified) noexcept {
        if (opaque_ && positive_unclassified <= ordinary_opaque_bytes_ && !bank_->snapshot().poisoned)
            return true;
        bank_->poison();
        return false;
    }
    void context_destroyed() noexcept {
        try {
            std::lock_guard<std::mutex> lock(replay_mutex_);
            if(replay_opaque_live_ || (replay_signature_resource_&&!replay_signature_resource_->empty())) {bank_->poison();return;}
            replay_signature_resource_.reset();replay_signature_payload_.reset();
            if (opaque_)
                bank_->retire_opaque_after_context_destroy(std::move(opaque_));
        } catch (...) {
            bank_->poison();
        }
    }
};
} // namespace luce::common
