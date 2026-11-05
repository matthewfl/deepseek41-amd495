# Deferred empty paged-KV payload during fresh cohort prefill

Source-only proposal, not implemented or admitted. Defer implementation until the actual2048-member cohort establishes enough batch-throughput benefit. No numerical policy, context capacity, four-slot capacity, guard, or compact/native baseline changes are proposed. No new environment flag is needed.

## Existing ownership and call path

`deepseek4_backend.cpp` initialization calls `readmit_materialized_workspace()` and `configure_mandatory_workspace()`, then `create_deepseek4_paged_cache()`, then constructs `DeepSeek4SeqEngine` with a reference to that cache's pool. Current fixed workspace is5,235,064,832B, including approximately5,158,993,920B paged-cache payload. These are receipt-specific figures, not a general geometry constant.

`deepseek4_paged_cache.cpp:create_deepseek4_paged_cache` creates pool metadata, tensor descriptors and one backend buffer, then clears the buffer. `free_deepseek4_paged_cache` also releases gathered runtime, destroys descriptors and resets the pool; it cannot be used for this optimization. `DeepSeek4SeqEngine`/slot manager/offload retain references to the pool. `ds4_paged_kv_planes` gives offload stable tensor pointers, not standalone copies of tensor data pointers: retaining descriptors could preserve that binding, but every borrower/capture still needs a lifetime audit.

`deepseek4_seq_engine.cpp:stage_text_prompt` qualifies a zero-position fresh prompt and seeds/reserves its physical block IDs before staging. Therefore a nonempty page pool is not proof that valid KV exists, and a zero decoding count is not proof of empty KV. `advance_adaptive_cohort` runs private `AdaptivePrefillStager` histories. On complete it calls `publish_adaptive_prefix` for each member, then `cohort.reset()`. `publish_adaptive_prefix` calls `import_deepseek4_paged_slot_range`: it requires global `dst.buf`, fences the producer and copies private raw rings, compressed groups, compressor/indexer state and Engram context into the reserved global pages. No global KV read is required by the fresh private computation itself.

`AdaptivePrefillStager::advance_layer` calls `release_chunk` before returning Complete, freeing band transports/graphs while keeping completed private cache/features. However `AdaptivePrefillPhaseWorkspace` in `deepseek4_graph.cpp` retains main/pre/post gallocr arenas until destruction. `deepseek4_retire_prefill_phase_metadata` only retires metadata, not their payloads. Coordinator reset occurs after imports; asynchronous Engram owners may also retain the phase workspace. Consequently current completion does NOT establish arena/global-KV exclusivity.

## Authority required before deferral

Only a scheduler-owned transaction covering all affected slots may certify deferral. It must establish no valid committed global KV, no restored/cached prefix with retained pages or state, no offloaded/suspended sequence awaiting restoration, no decoder, no pending normal gathered operation, no prefix save/restore or page-copy operation and no in-flight captured graph borrowing global data. All participants must be fresh private-prefill eligible; any continued/nonempty request takes the existing fully materialized path. Logical reservations for this same fresh transaction are permitted and remain owned, without pretending they already contain computed KV.

Gate new requests, prefix/offload operations and mode changes while payload is deferred. Validate request identity, slot generation and reservation ownership again before publication. Empty-state authority must cover prefix-store/offload owners as well as visible live slots; never evict, drop or offload existing KV to manufacture eligibility.

## Peak accounting

Let G be global paged payload (~5.159GB), F other fixed owners (~0.076GB), E the complete large-cohort execution envelope excluding G, H the completed private histories/features retained for import (~2.1GB histories in the current four-member proof), and I remaining import/control/transient owners. Current conservative overlap is F+G+E. A qualified phase protocol may use:

`peak = max(F + E, F + G + H + I, ordinary_materialized_fallback_peak)`

Add immutable weights, metadata/nonworkspace owners and the unchanged host guard according to their actual existing ledger; do not count H twice if already included in E. G and H are NOT mutually exclusive: the source histories must survive until D2D imports finish. Only the large compute arenas can exclude G. This could remove up to G from compute peak, not promise5.159GB net savings in every phase. Configured401408 capacity/four slots and logical page reservations remain unchanged. The allocator must prove global rematerialization fits before admitting the transaction, not hope memory becomes available afterward. No4096 admission claim follows from arithmetic alone; actual producers, allocator padding and fallback union must be measured/proven.

## Small interface boundaries

1. Separate paged payload ownership from the persistent plan/pool/descriptors. A typed empty-payload transaction can defer or retire only the buffer and later rematerialize/rebind exactly the same tensor layout, preserving pool identity. Clear stale tensor data/buffer bindings safely; do not reuse dangling addresses or free descriptors. Fence and evict all gathered graph payload/captures before rebinding. Audit offload/prefix access against the materialization state.
2. Add a completed-cohort transient-retirement operation: require every surviving member Complete, fence all GPU users, retire main/pre/post gallocr payloads and boundary/band scratch while retaining member cache/features and logical reservations. It must release arenas explicitly even when asynchronous IO retains the phase control object, or wait for those owners without deadlocking the worker. No active graph borrower may survive.
3. Rematerialize global payload under the already-proven commit budget; import each member, fence, and publish normal slot readiness only after its complete import. Then release private histories and the deferral transaction. Do not allow a decoder or prefix publication to observe partially imported data.

Cancellation before import discards only fresh private results and their reservations after all users fence. If other fresh members continue, retain the deferral state until their commit or cancellation. Before reopening ordinary admission/decode, rematerialize the empty global payload (or enter an explicit terminal/unavailable state if allocation fails); never expose missing payload as usable capacity. Cancellation/failure during import must clear/reset affected slot authority and prevent partially imported state from becoming visible. Existing cached/continued paths retain their original owners and fallback throughout.

This is a substantial ownership/startup-admission change, not a configuration adjustment or a justified implementation yet. The current2048 canonical-policy qualification remains the priority.
