# Optional graph owners and bounded signature storage

Actual v6 failures had two distinct owners. The gathered verifier retains up to24 fused graphs; the10GiB decode-attention setting controls a different per-layer cache. Bank-aware graph LRU reclaimed individual graph allocations but spent every remaining byte without preserving planned future feature windows. A later cached-prefix restore needed7,864,320B before reaching any graph-allocation callback. Separately, signature vectors allocated from the general16MiB control PMR and failed after shape churn, including fragmented cases where total free bytes exceeded the requested contiguous vector.

Optional gathered graph admission now preserves the loader-published feature watermark, without another reservation or admission credit. The serialized mandatory allocation boundary can call `deepseek4_make_room_paged_gathered`: it fences before destroying optional graph owners, invalidates their captured executables and releases their metadata/upload/arena owners, preserving canonical KV/compressor/Engram/prefix state. It reclaims toward the watermark but, after exhausting optional graphs, returns success when the actual request fits; already-materialized mandatory windows do not require a second watermark reservation. Consumer calls are supplied separately by the memory-agent commits.

A replay-capable provider now materializes one explicitly admitted8MiB locked-host signature payload when constructed, before optional graph churn. A fixed six-allocation coalescing resource owns all signature vectors inside that payload. They no longer compete with or fragment the16MiB control PMR. The8MiB aggregate signature cap,32768 aggregate HIP-node cap,256MiB opaque driver reservation, and cache entry count remain unchanged. Provider changes clear old entries and rebind allocators before releasing the old resource. Teardown rejects live signature slices or executable permits, then unmaps the payload before retiring its real bank ticket.

The additional8MiB physical owner is charged exactly once as a fixed `StartupWorkspacePlan::replay_signature` component in generic AR/diagnostic and derived MTP/cohort plans. It is outside optional execution surplus, so selecting an execution floor cannot erase it. This is an explicit charge, not a larger signature/control cap or reclassified opaque allowance.

CPU checks passed: fixed-slab repeated churn with fragmented general PMR; exact8MiB allocation and hard overflow; provider physical booking/retirement; denied slab construction with no orphan opaque booking; existing opaque-quota tests; startup fixed-component/admission arithmetic. Backend and graph fixture translation units compile. Actual GPU shape-churn/replay and four-prefix restoration evidence follows in a separate fixture commit against the fresh paired archive; this source/API commit does not claim that integration test has already passed.

## Bounded GPU regressions

`DS41_ENGINE_FIXTURE_CASE=cache-pressure ds41-gpu-paged-mtp-engine`
now drives the actual SeqEngine through four 129-token synthetic prompts,
q4/q8/q12 and mixed-width cohort shapes, eight retained checkpoint feature
owners, retirement of every request, and four simultaneous 128-token restores.
Each restored slot's KV/compressor snapshot and complete feature tail equals
its saved checkpoint exactly. Continuations check finite features, consumed
positions, output counts, and unpoisoned physical/accounted bank bounds.
This uses a 2 GiB component bank, four 512-token slots, and the maximum
legal 16 physical blocks. Its four-window watermark is 20,971,520 bytes.

Measured on gfx1151 with the production cache/provider patch:

```
PASS cache pressure eight_prefix_owners four_restores window_bytes=5242880 watermark=20971520 cold_rounds=144 restore_rounds=9 used=2087358464->2057940992 peak=2140446720 cap=2147483648
```

The run executed seven four-row, eight eight-row, six twelve-row and mixed
11-/3-row target rounds. Bank-aware LRU repeatedly retired optional graphs;
peak accounting stayed below capacity. This is allocation/lifetime coverage,
not a model quality or throughput result. The fixture intentionally disables
the admitted CUDA pool arena: its random draft's 128-row context projection
has no retained-MMQ arena proof. Consequently its replay counters are zero
and its explicit replay fallback is `missing_admitted_pool`.

Replay is qualified separately using the existing owned actual GGML FFN
operator fixture, with the new provider-backed signature slab:

```
DS41_COHORT_GRAPH_TEST=1 DS41_COHORT_REPLAY_TEST=1 DS41_COHORT_REPLAY_TOPOLOGY_TEST=1 ds41-gpu-paged-mtp-target
q8  topology_nodes=9001  captures=1 replays=4 fallbacks=0
q12 topology_nodes=19491 captures=1 replays=4 fallbacks=0
q12 topology_nodes=32768 captures=1 replays=4 fallbacks=0
q12 topology_nodes=32769 captures=0 replays=0 fallbacks=1 unsupported_graph_or_arena
signature_capacity_peak=4030804 hip_nodes_peak=18
```

All positive cases compare actual writable outputs and all-N journals exactly;
the hard-limit negative executes its journal once. The two GPU regressions
prove separate boundaries; they do not claim combined production-engine
replay under the synthetic drafter. Both run through the shared GPU flock.
