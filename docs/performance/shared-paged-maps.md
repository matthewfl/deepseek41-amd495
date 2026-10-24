# Within-round shared paged maps (opt-in)

`--shared-paged-maps 1` enables `LUCE_DS41_SHARE_PAGED_MAP_INPUTS=1` after qualifier environment sanitization. Default is zero. Local speculative verification q1..5 shares immutable physical-map owners and GPU input spans across layers with identical compression ratio and source capacity. Bulk prefill, hybrid and padded-history paths keep their existing implementation. Bucketed compressed maps remain supported.

Each invocation still validates the current block table and reconstructs chronological physical rows. Nothing caches page identity across rounds. Owner lifetime ends after upload; graph tensors own the copied indices. Every consumer of shared spans reads them; scatter inputs and prefix journals remain per layer. Shape keys distinguish enabled policy and stable first-visit geometry classes. Admission retains the conservative legacy input envelope.

## Executed evidence

Artifacts: `/home/llm-server/.cache/ds41-runs/map17/`.

Actual changed-source maintained paged-target fixture passes OFF and ON at 64K with map buckets, q1..5, retained prefixes, cancellation/rollback, COW and reused slots. Log comparisons report NMSE=0/maxabs=0. Separate unbucketed short and long ratio2/128 runs pass. The long fixture's stale combined-attention expectation was corrected from q<=3 to production's existing q<=5 in both modes.

CPU range tests independently reconstruct raw and compressed physical identities for ratios0/1/2/4/128, q1..5, boundary positions through65663, padding, changed COW tables, owner/reset and inconsistent-span guards.

The 40-layer component model uses actual row preparation and filling, with fragmented page tables and model ratios (2 uncompressed,18 ratio2,20 ratio1 layers). It measures actual backend upload from noncoherent pinned memory and verifies readback bits. At q3, logical upload falls22,966,272→1,189,376 bytes; measured full prepare/fill/upload wall14.643→1.526 ms. Upload alone2.007→0.175 ms. These are bounded component/model timings, not serving speedups. The retained-vector CPU-only screen separately measured6.575→1.215 ms, illustrating sensitivity to destination setup and memory conditions. No full-model performance claim is established.

Reproduce CPU and actual upload screens with:

```
python3 tools/check_shared_paged_maps.py --build /path/to/existing/build/server --output /tmp/shared-map-screen
```

This helper holds the campaign GPU flock and writes only its output directory. For maintained native target coverage, build `ds41-gpu-paged-mtp-target`, then run through `tools/run_gpu_test.py` with `DS41_SHARED_MAP_VALIDATION=0` and `1`, `DS41_PAGED_TARGET_64K=1`, `DS41_PAGED_MAP_BUCKET_TEST=1`; serialize under the same flock. `DS41_SHARED_MAP_TIMING=1` enables per-step prepare/fill/upload component logs without a GPU-op callback.

## Integrated master validation (2026-10-24)

Master `2841091` was built with 32 build threads under the shared GPU lock. The integrated CPU range test, maintained 64K paged-target fixture with sharing OFF and ON, and the public DSpark serving-session fixture with sharing ON all passed. Long-position logit and feature comparisons reported NMSE=0 and maximum absolute difference=0, including rollback and reused buckets. Logs are under `/home/llm-server/.cache/ds41-runs/shared-maps-master-validation/` (`ranges.log`, `target64k-off.log`, `target64k-on.log`, `session-on.log`).

The full normal qualification is running under `/home/llm-server/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-blocking-sharedmaps-v1/`. It preserves the prior blocking-wait q3 configuration and adds only shared maps. Linux reports balanced mode; both OS policy and chassis mode are unchanged. Component gains remain unproven as serving throughput until that run completes.

## Full normal serving result

The run completed with GDB exit0 and headline eligibility: cold prefill509.0467TPS, sustained cold decode14.5768TPS (127 post-prefill outputs /8.7125s), continued decode17.4125TPS (63 outputs /3.6181s;65,663 cached tokens). The goal remains unmet because cold decode is below17TPS. This does not promote a component timing into a serving claim.

Actual full-set time excluding Engram wait fell to0.6984ms/round cold and0.6474ms continued, versus4.8155/4.9372 in the prior blocking run. Exposed Engram waits were10.9595/4.7080ms, versus6.0330/1.8191; worker read time also increased. Cold rounds increased53→56 for the same127 outputs, so roster/proposal differences and reduced I/O overlap prevent an isolated throughput attribution. Sharing remains an exact, tested metadata reduction, not a demonstrated solution to the cold-decode gap.
