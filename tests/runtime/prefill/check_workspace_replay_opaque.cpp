#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){
 auto pool=PinnedOwnerPool::create(1u<<20);
 auto bank=MandatoryWorkspaceBank::create_pinned(pool,2048);
 // Ordinary opaque reservation is preserved even if replay is not configured.
 auto ordinary=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,1024,pool);
 assert(bank->snapshot().opaque==1024 && !ordinary->acquire_eager_replay_opaque(1));
 assert(ordinary->ordinary_opaque_bytes()==1024 && ordinary->replay_opaque_bytes()==0);
 ordinary->context_destroyed();assert(bank->snapshot().used==0);ordinary.reset();
 // Atomic sum admission: a denied combined booking leaves no half reservation.
 try{auto denied=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,1900,pool,256);assert(false);}catch(const std::bad_alloc&){}
 assert(bank->snapshot().used==0 && !bank->snapshot().poisoned);
 try{auto overflow=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,SIZE_MAX,pool,1);assert(false);}catch(const std::overflow_error&){}
 assert(bank->snapshot().used==0 && !bank->snapshot().poisoned);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,1024,pool,256);
 assert(provider->total_opaque_bytes()==1280 && provider->ordinary_opaque_bytes()==1024);
 assert(provider->replay_opaque_bytes()==256 && bank->snapshot().opaque==1280);
 assert(!provider->acquire_eager_replay_opaque(257));
 auto permit=provider->acquire_eager_replay_opaque(256);assert(permit);
 assert(!provider->acquire_eager_replay_opaque(1));assert(bank->snapshot().used==1280);
 assert(provider->validate_opaque_residual(1024));permit.reset();
 assert(!provider->eager_replay_opaque_live() && bank->snapshot().opaque==1280);
 provider->context_destroyed();assert(bank->snapshot().used==0);provider.reset();
 // A live executable permit retains its provider and rejects early teardown.
 auto lifetime_bank=MandatoryWorkspaceBank::create_pinned(pool,2048);
 auto lifetime=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,lifetime_bank,1024,pool,256);
 std::weak_ptr<MandatoryWorkspaceCudaProvider> weak=lifetime;
 auto live=lifetime->acquire_eager_replay_opaque(256);assert(live);lifetime.reset();assert(!weak.expired());
 auto retained=weak.lock();retained->context_destroyed();
 assert(lifetime_bank->snapshot().poisoned && lifetime_bank->snapshot().opaque==1280);
 live.reset();retained->context_destroyed();assert(lifetime_bank->snapshot().used==0);
 retained.reset();assert(weak.expired());
 // Added replay headroom cannot be relabeled as ordinary residual coverage.
 auto strict=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,1024,pool,256);
 assert(!strict->validate_opaque_residual(1025));assert(bank->snapshot().poisoned);
 strict->context_destroyed();assert(bank->snapshot().used==0);
 // The real capture quota gets one physical8MiB signature slab. Both the
 // full-capacity boundary and failed construction retire exactly once.
 const size_t replay=size_t(256)<<20,signature=size_t(8)<<20;
 auto slab_bank=MandatoryWorkspaceBank::create_pinned(pool,1024+replay+signature);
 auto slab=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,slab_bank,1024,pool,replay);
 assert(slab->eager_replay_signature_bytes()==signature);
 assert(slab_bank->snapshot().physical==signature&&slab_bank->snapshot().used==1024+replay+signature);
 auto *resource=slab->eager_replay_signature_resource();assert(resource);
 void *all=resource->allocate(signature,1);resource->deallocate(all,signature,1);
 slab->context_destroyed();assert(slab_bank->snapshot().used==0&&!slab_bank->snapshot().poisoned);
 auto denied_bank=MandatoryWorkspaceBank::create_pinned(pool,1024+replay+signature-4096);
 try{auto denied=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,denied_bank,1024,pool,replay);assert(false);}catch(const std::bad_alloc&){}
 assert(denied_bank->snapshot().used==0&&!denied_bank->snapshot().poisoned);
 puts("PASS disjoint replay/ordinary quotas, atomic admission, overflow, single permit, no extra credit");
}
