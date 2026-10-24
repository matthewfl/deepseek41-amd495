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
