# Borrowing inference workspace for serialized quality checks

This is a design proposal and CPU accounting proof. It does not change production admission. The current separately admitted quality quota remains in force until the source plan and its allocation coverage are reviewed.

The proposed startup accounting keeps the16MiB pinned teacher/owner arena, host8GiB, future MTP8GiB and the existing inference workspace promise (16GiB normally,8GiB in the explicit short diagnostic profile). A quality workspace cap, for example512MiB, becomes a temporary **subset of that inference promise**, not another512MiB startup promise. This is permitted only in a serialized owner phase that prevents foreground inference from overlapping the private quality state.

## First implementation: actual freed workspace receipts

Use the existing `OptionalWorkspaceLoans::Category::ReleasedWorkspace` convention. The quality subset starts fully committed: a newly created ledger lends nothing. Do not classify it as `AdmittedPersistentSessions`, which would make the subset immediately spendable without evidence.

A proposed typed owner API is:

- `begin_quality_workspace_phase(cap)` closes GPU admission and returns an execution-owner token. It requires monolithic, non-paged, non-cluster execution, no other workspace phase, and a normal/cancellable maintenance state.
- `retire_inference_scratch(token)` synchronizes all affected streams, retires native captures that retain temporary addresses, releases disposable foreground shape arenas, and trims free legacy backend pool blocks. It produces an owner-tagged, one-use `FreedInferenceWorkspaceReceipt` with an allocation epoch. It cannot include weights, pinned expert baselines, teacher storage, source-index metadata, or persistent session snapshots.
- `lend_quality_subset(token, receipt, cap)` credits at most `min(receipt.bytes, cap)` from the mandatory promise. If the bounded private job needs the full cap and the receipt is smaller, defer the job. Never infer credit from being idle.
- `finish_quality_workspace_phase(token)` succeeds only after all private buffers, pending GPU users and loans have retired. It reacquires exactly the transferred inference promise and invalidates stale physical telemetry before reopening foreground admission.

The existing HIP legacy pool trim is a useful receipt source: it synchronizes, invalidates captures, frees actual cached allocations and counts successful frees. Its VMM pool variant returns zero, so that path cannot invent a receipt. GGML graph allocator frees can be counted additionally only when their physical owner confirms actual release; summing stale `buffer_get_size()` values after an allocator retains its arena is insufficient.

This first path can legitimately defer initial quality until a foreground request has created disposable scratch. That is preferable to silently lowering a reservation. A64K request is likely to produce a useful receipt; a tiny q1 warmup is not guaranteed to free512MiB. Compact publication remains gated until the initial quality baseline completes; source IO and teacher loading remain outside the inference path.

## One phase owns the transferred promise

Quality and existing MTP snapshot phases must use one common inference-workspace transfer bank or an explicitly exclusive phase token. Independent local quotas and a shared physical counter alone are insufficient: the same freed512MiB must not authorize both a512MiB quality phase and a256MiB MTP phase simultaneously. Receipts are consumed once and invalidated when mandatory workspace is restored or a new foreground allocation epoch begins.

The execution owner's mode is one of normal serving, quality, MTP verification, or closed recovery. Queued HTTP foreground guards are not active GPU users. A new request can cancel a quality job, but the owner must perform cleanup and restore the workspace promise before executing that request. It must not wait for queued foreground guards while holding the sole execution owner.

Incremental quality jobs may retain their phase token and private state across rows only while foreground GPU admission remains closed. Every owner-loop entry checks queued work, pressure, stop and generation changes. Cancellation uses the same cleanup sequence as success; a failed retirement/restoration poisons readiness rather than falling back to an unaccounted allocation.

## Retained scratch and total allocation coverage

The current quality adapter tracks private GGML contexts, graph arenas and host vectors, but its log explicitly excludes backend scratch and native graph executables. A phase implementation must account for those too before claiming a hard private cap. Options are a scoped backend allocation budget for new physical pool blocks plus executable storage, or a separately justified upper bound retained inside the quality cap. A512MiB cap for tracked tensors plus unbounded additional scratch is not a512MiB phase.

At phase entry, synchronized, address-dependent foreground captures must retire before cached scratch is freed. Do not treat cached shapes or their gallocr arenas as disposable merely because no request is running. At phase exit:

1. Synchronize private GPU work and retire all private native captures.
2. Free sandbox KV, its graph allocators, graph workspace, embeddings, HC vectors and private output state.
3. Release/trim phase-created cached backend allocations that would otherwise survive as extra retained scratch. Any deliberately retained allocation must be explicitly reclassified and charged to the mandatory inference allocation ledger before credit is restored.
4. Restore the routing journal while its pinned owner and payload leases remain alive.
5. Refund physical bookings only after the owning buffers have actually freed/unmapped; restore the inference promise after all bookings reach zero.
6. Reopen foreground GPU admission. Background result persistence can continue using its separately bounded CPU metadata, without retaining the private workspace phase.

Persistent session snapshots remain resident and charged to their independent startup quota. They are not forcibly evicted to fabricate a quality receipt. All ledgers share the existing pinned physical-booking counter. Host8GiB plus the current unmaterialized MTP promise remain in the physical gate. A future-only deficit pauses optional work; it does not authorize severe baseline eviction.

## Optional later path: verified never-materialized workspace

A first quality check need not wait for a foreground request if an owner can produce a complete bound:

`retained foreground workspace upper + other mandatory workspace upper + quality private hard cap <= admitted inference workspace`.

This is a typed, epoch-bound `UnusedInferenceWorkspaceCertificate`, not a raw free-memory number. It must cover CPU mappings, retained vectors, graph allocator capacities, cached backend pools, native executables and relevant shared/driver scratch. Unknown coverage rejects the certificate. Use a conservative device-workspace upper bound only by subtracting **proven device-charged weights** from total device use. Hostmapped/spilled weight buffers cannot be subtracted from HIP usage, even if they present native GGML buffer identity. CPU workspace requires its own bound.

A raw `hipMemGetInfo` sample, an idle flag, a negative/saturated subtraction, or assuming all16GiB was never allocated is not proof. The physical/cgroup gate and shared booking counter still apply after the logical transfer. This later certificate path remains unqualified until allocation coverage exists; the actual-free path above is the recommended first implementation.

## CPU proof and limitations

`experiments/check_quality_phase_ledger.cpp` uses the actual production `OptionalWorkspaceLoans` and pinned snapshot allocator. Byte values are scaled for a small CPU test: a16MiB promise contains a512KiB transferable subset. A768KiB tagged temporary mapping is genuinely locked, unlocked and unmapped before its receipt is issued. The test verifies:

- No lending before a receipt; wrong-owner, insufficient and stale receipts are rejected.
- A shared persistent-session booking can deny quality borrowing through the common physical gate.
- Private storage is genuinely pinned; a live buffer prevents promise restoration and foreground admission.
- Buffer destruction returns physical pinning before loan refund; restoring the promise invalidates old telemetry.
- A never-materialized arithmetic check rejects incomplete domains, exhausted capacity and invalid overflow-like bounds.

The proof passes without GPU or model loading. It validates accounting and lifetime ordering, not actual GPU receipt generation, backend scratch bounds, production exclusivity or64K peak memory. Those are explicit integration gates. The existing actual-freed MTP phase is a useful model, but its receipt cannot be reused or silently shared with a concurrent quality phase.
