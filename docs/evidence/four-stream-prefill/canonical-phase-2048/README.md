# Conditional single-chunk phase arena qualification

The old SUM policy and conditional canonical policy produced identical complete state dumps for initial counts 1–4. `paired-results.json` records bytes, SHA256, actual child exit codes, and completion of journal/lifecycle checks. Cases include mixed native/compact experts, causal KV-only work, real Engram, tails 6/7/8, cancellation, generation retirement, malformed-cap ordinary fallback, and restored-cache hits. The same binary/backend and production executor defaults were used on each side, with the arena-chunk environment deliberately set to128MiB; the typed policy forced one chunk.

This qualifies the memory-owner change, not overall serial-versus-packed numerical equivalence. Count1 passed the strict serial numerical comparison. Counts2–4 retained the pre-existing strict numerical failures and exited1 on BOTH policies; their complete state dumps nevertheless match byte for byte. The test driver preserves those failures separately.

## Payload and physical charge

The historical log marker `CANONICAL_PHYSICAL` was misnamed: its highwater is `ggml_gallocr_get_buffer_size`, an allocator PAYLOAD measurement. Maximum observed payload was2,617,640,576B, equal to the toy fixture payload cap. Its 4KiB page charge is2,617,643,008B. Production metadata cap is2,617,647,104B. Backend `ggml-cuda.cu` reserves `ggml_cuda_workspace_page_charge(size)` for GraphBuffer allocations; conditional ownership permits exactly one main chunk. This source-derived page charge is not an independently measured mapped-byte or bank-class peak. Other bank owner classes remain separately charged by the full floor. Commit2924cbd corrects labels and adds sampled aggregate Stager-bank instrumentation, but that reporting-only addition was NOT executed before the production screen; no measured bank peak is claimed here.

## Complete production metadata receipt

Fresh ABI metadata producer completed8211 packed-family graphs. Conditional floor13,273,022,464B includes4,202,496B for bounded preflight keys/cache and preserves ordinary401408/512 fallback, fixed owners, kernel pool and host guard. Shared main payload cap2,617,647,104B replaces old shared all-temporary sum3,849,904,128B under the exact canonical policy. The net floor reduction is1,228,054,528B.

Actual prepared model exact prefix131071, rows2048: complete chunk/layer/cone preflight selected2048, peak2,542,726,400B, cold CPU296.629ms. The old postload availability sample would exceed the new floor+fixed+8GiB guard by490,672,128B; future available memory and serving performance still require actual validation. No fullmodel inference is part of this receipt.

`bench/qualify_canonical_prefill.py` is the maintained paired runtime driver; `tests/runtime/check_prefill_phase_policy.cpp` checks policy, checked credit, malformed proofs, fallback selection and cache regression. Runtime qualification sessions24910 and66753 completed; final session66753 repeated mixed4 after tightening the central policy and reproduced the old-SUM SHA256. Exact environments are retained here. Binary dumps are omitted; hashes and byte counts are retained. No4096 family admission is established.

## Serving endpoint-checkpoint regression

Serving requests legitimately carry checkpoint=prefix as a capture endpoint. Cohort execution unconditionally passes checkpoint0 into each member. Earlier preflight incorrectly measured the endpoint as an intermediate yield and declined the optimized path. Fix79f37df measures executed checkpoint0 without relaxing planner constraints; the original endpoint remains in the cache key.

Session72108 rebuilt the fresh private ABI and ran one mixed4 endpoint=prefix4102 case. Actual dispatch selected2048, invalid-cap fallback and restored-cache hit passed, and the full179,138,344B dump matched the retained SUM SHA exactly. All lifecycle/journal checks completed; child exit1/42 pre-existing numerical failures remain reported. The new sampled Stager-bank telemetry is NOT graph-buffer physical usage: it sampled81,920B in that domain while graph owners use other domains. It cannot independently validate a physical peak. Payload2,617,640,576B and source-derived page-charge bound2,617,643,008B remain separately labelled.
