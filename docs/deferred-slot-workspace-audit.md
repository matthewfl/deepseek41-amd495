# Deferred slot workspace audit — 2026-11-15

Read-only audit of the normal four-slot, 460800-token HIP/MTP configuration after demand-funded KV/kernel admission and phase-aware row recovery. No GPU work, serving changes, or admission changes were made for this audit.

The directly identifiable allowance for three unused slots is approximately **215 MB**, not several GiB. Most session payloads are already physically allocated only when used; their startup logical reservation remains sized for four slots. The large prefill envelope belongs to one serialized staging owner, not four independent slot arenas.

## Startup bank inventory

The saved production receipt `state/qualification/prefill-fp4-20261115/demand-kernel-seed-journal.log:33` records this complete 8192-row, warm-history text profile. These are admission bytes, not a claim that every owner is physically resident at idle.

| Execution component | Bytes |
|---|---:|
| Prefill native | 9,530,572,800 |
| Prefill host | 398,598,144 |
| Prefill metadata | 397,905,920 |
| Shared HC | 315,265,024 |
| Verifier | 1,589,686,272 |
| MTP execution graphs | 350,609,408 |
| Engram immutable | 520,192 |
| Ordinary opaque platform | 1,073,741,824 |
| Replay opaque quota | 268,435,456 |
| Kernel arena policy | 674,160,640 |
| Fenced prefill/verifier phase overlap deduction | −1,589,686,272 |
| **Execution floor** | **13,009,809,408** |

The fixed addition is **556,638,208 bytes**: canonical paged backing 126,066,688; checkpoint state 64,831,488; transport 2,760,704; permanent MTP/session allowance 354,590,720; replay signature slab 8,388,608. Total startup bank: **13,566,447,616 bytes**. Later operating/history publication can raise the bank; the observed 14,142,148,608-byte bank is not a second startup bucket.

The producer adds these execution components at `runtime/src/deepseek4/startup_execution_working_set.cpp:96` and `:116`; the phase deduction is at `:138`. Fixed owners are composed at `runtime/src/deepseek4/startup_workspace_plan.h:98` and `:126`. Shared immutable draft weights, the host guard, and the expert transition pool are separately admitted; none is free bank credit.

## Slot-dependent allowance

The actual draft metadata has embedding 5120, three capture layers, a 128-row window, three draft layers of head dimension 512, block size five and vocabulary 129280. Applying the production header-only planner, with configured context 460800, gives:

| MTP component per slot | Bytes |
|---|---:|
| Target feature window | 7,864,320 |
| Projected-context ping-pong | 1,572,864 |
| Portable host-context fallback | 786,432 |
| Sampled request scratch, page charged | 42,950,656 |
| Sampling/controller metadata | 8,192 |
| **Per-slot subtotal** | **53,182,464** |

`runtime/src/deepseek4/paged_mtp_memory_plan.h:49` derives these owners; `:64` multiplies by configured slots. Four-to-one slots removes **159,547,392 bytes** from that subtotal. The separate prefix-feature count at `:67` is eight checkpoint owners plus configured slots, adding another **23,592,960 bytes** for three unused slot capture allowances. MTP slot-dependent difference: **183,140,352 bytes**. Shared round/rollback and cold-capture owners do not change with slot count.

Canonical raw KV is 5,242,880 bytes per slot in the 40-layer geometry. Three unused slots contribute 15,728,640 bytes, plus approximately 73,728 bytes of compressor state in the production geometry planner. Compressed page payload follows the separately demand-funded shared physical block count, **not slots × full context**. See `runtime/src/deepseek4/deepseek4_paged_cache.cpp:204` and `:211`.

Checkpoint state is priced for eight retained prefixes plus four slot captures, at 5,402,624 bytes per owner in this profile. Three unused captures contribute **16,207,872 bytes** (`runtime/src/deepseek4/startup_workspace_plan.h:101`). Together the directly identified unused-slot amount is **215,150,592 bytes**, before minor allocator metadata/alignment differences.

These totals were calculated by a CPU-only program invoking the existing production planners, not measured by allocating replacement payloads. They are potential reductions to a future complete admission proof, never current actual-free receipts.

## Physically lazy versus logically reserved

`runtime/src/deepseek4/deepseek4_seq_engine.cpp:69` creates an MTP slot only when its first speculative step needs one. Target windows, request scratch and the session are then allocated for that slot. They are released with request/slot retirement. Pricing four slots at startup therefore reserves capacity for absent owners rather than necessarily pinning their payloads immediately.

The MTP planner assumes sampled scratch (`paged_mtp_memory_plan.h:53`). `ensure_mtp_slot` instead passes the request's actual sampler need to `DSparkHostScratchGeometry` (`deepseek4_seq_engine.cpp:100`). At this context, raw sampled scratch is 42,946,684 bytes versus 3,445,760 for greedy execution: about **39.5 MB additional logical slack for one active greedy slot**. This is separate from, and must not be added again to, the sampled scratch already counted for unused slots. See scratch layout at `runtime/src/deepseek4/dspark_host_scratch.h:70`.

The eight entirely absent retained-prefix owners contribute another approximately **106 MB** of feature/checkpoint allowance, independently of the three unused slot captures. Prefix state is materialized on publication, not as eight eager checkpoint payloads (`runtime/src/deepseek4/deepseek4_seq_prefix.cpp:282`). Existing immutable prefix readers can outlive eviction; their tickets must remain until actual destruction.

## Verifier and replay

Reducing configured slots does **not** justify a fourfold verifier reduction. `runtime/src/deepseek4/deepseek4_graph.cpp:9032` separately covers serial speculative widths one through five and concurrent widths one through configured slots. A single live sequence still requires the five-row MTP topology. Host-history and control/malloc-rounding bounds also use five-row maxima (`:9029`, `:9147`). The optional upload cache inventory at `:9145` is explicitly excluded from mandatory bytes. No multi-GiB slot-related verifier saving is established.

Replay has a fixed **256 MiB logical opaque quota**, not four 256 MiB per-slot allocations. Provider construction atomically books ordinary and replay quotas and physically creates one **8 MiB signature slab** when replay capability is enabled (`runtime/src/common/mandatory_workspace_cuda_provider.h:217` and `:224`). Executable creation later borrows that quota (`:251`). The separate ordinary **1 GiB platform bound** is an explicit conservative residual, not measured reclaimable private memory (`:204`). No credit may be manufactured by subtracting it from telemetry. The pinned owner-metadata pool defaults to 16 MiB (`runtime/src/common/pinned_owner_pool.h:120`), not a hidden GiB per slot.

## Safe future design, if these smaller savings become useful

Keep configured slot IDs/capacity stable. Add an owner-thread admission dimension for actual session count and sampler scratch class; fund a newly admitted owner **before** allocation, with complete updated proof/cache identity. Preserve serial q5 verifier/MTP capability. Before lowering the slot allowance, retire the departing session, feature aliases and callbacks, and wait for actual physical tickets/readers to leave. Update feature headroom and prefix-cache competition together; `reclaim_feature_headroom` currently protects the configured feature watermark (`deepseek4_seq_engine.cpp:58`).

Canonical slot-ring deferral additionally needs a sparse slot-to-physical-ring mapping, or a fenced buffer migration that preserves existing slot IDs, state and prefix references. Changing the configured slot count in the existing contiguous tensors would invalidate current addresses and is not a safe shortcut.

Deferring replay capability requires its own funded readmission for the signature slab and executable quota, with proof that all old graph/replay users have retired. The present combined opaque booking is not independently resizable by editing a counter.

No implementation is recommended for the approximately 215 MB slot ledger saving in the current throughput investigation. The materially larger retained allowance remains the reproducible prefill/history/row working set. Its physical buffers and its logical capacity must continue to be distinguished when evaluating how much space native experts can use.
