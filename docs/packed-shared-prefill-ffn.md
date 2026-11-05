# Packed shared-expert projections

Source candidate based on e21569c. The high-level packed FFN adapter now joins
member-normalized columns once, evaluates one shared gate/up/down branch at
total rows, and passes the same normalized tensor to routed bulk FFN. Shared
member views select contiguous column ranges; the compositor consumes the
packed shared result directly without concatenating those views. Normalization,
learned/hash routing, captures, request/position identities and journals remain
per member. One-member geometry is unchanged.

MXFP8 still takes the established exact BF16 weight decode, BF16 activation
rounding, F32 accumulation and established result boundary. No precision mode
or kernel is changed. Wider GEMM geometry can change float payloads, so strict
bitwise equality is retained for normalized inputs, IDs, routing and journals;
shared/final output comparisons explicitly report NMSE/maxabs and use bounded
numerical tolerance. This does not establish model quality.

Allocation sizing already invokes this exact high-level adapter through
`deepseek4_size_packed_prefill_ffn`: the updated graph is measured by existing
gallocr/pool and finite-family schema checks. No floor constant, capacity,
external classification or admission guard is weakened. New actual receipts
are required before activation; shared BF16 scratch grows with total rows and
must not be inferred to fit from old per-member receipts.

CPU composition test passes for1..4 unequal members, verifies shared/bulk input
identity, exactly one shared branch, independent captures and malformed packed
shape rejection. The production graph translation-unit build, fresh metadata
receipt and GPU numerical test remain pending while the128K serving run owns
the GPU. No performance or qualification claim.

After release, compile the existing fixture against this source and paired
unchanged-ABI libraries under the shared flock; then run with:

```
DS41_PACKED_SHARED_MXFP8=1 DS41_PACKED_SHARED_ROWS=512 <fixture>
```

The fixture uses actual production-sized5120/2304 shared matrices with finite
random MXFP8 payloads and real384-expert compact/native bulk kernels, comparing
four original independent cached FFN graphs. It separately retains/compares
shared outputs so routed expert output cannot hide shared-branch error. It
checks exactly three shared GEMMs, graph node count/metadata use, learned/hash
routing, active mixed4/16 formats, all independent journals and full graph
capture/replay. Default F16 and unequal96/97/98/99 cases remain available.

## Qualification update

The pending build/test items above are now completed on paired main source
9fe9b0f (production49b8420 plus count/metadata fixes). One combined private TU
contains the actual main owner fixture/graph implementation and the numerical
fixture; its binary serves both numerical and metadata commands. The runner's
renamed numerical-main dispatch supplies explicit --run. Sessions50630 and65504
exited0 under the shared GPU flock. No full model was loaded.

Actual random MXFP8 shared weights at5120/2304 and384-expert compact/native
payloads pass counts1..4, learned/hash routing and compact/mixed4/16 scenarios
at BOTH512 and2048 rows/member (32 scenarios total), eager and full raw-HIP
capture/replay. Shared output is compared separately from routed final output.
At2048/member, worst shared-output NMSE5.35e-8/maxabs0.001953125; final-output
NMSE1.10e-10/maxabs0.001953125. At512/member, worst shared NMSE2.52e-9 and final
NMSE4.80e-12. Normalized inputs, routing weights, selected IDs and entire
independent journals remain exact. There are exactly three shared GEMMs for
every member count. Logs include node/metadata counts and binary/source hashes.

Fresh actual-model metadata sizing measures8211 graphs (one exact metadata
class, all uniform effective rows6..2048 and counts1..4 plus40 actual layer
bindings). Complete configured401408×4 proof: packed all-temporary bound
2,954,981,376B, packed arena2,617,647,104B, max94nodes, kernel pool466,829,312B,
complete execution floor14,501,076,992B. Serial attention still sets the shared
phase peak3,849,904,128B. The integrated retired-metadata credit contributes
to the lower floor; this does not claim packed shared GEMMs lowered that peak.

These are numerical/kernel-graph and separate allocation proofs. The random
fixture uses diagnostic allocations and raw HIP capture, not the production
bank/resident invocation lease. Parent's actual coordinator tests separately
cover production lifetime/admission. No serving throughput improvement or
whole-model quality claim follows from these tests. Numerical tolerance is
necessary because wider GEMM changes floating summation/rounding geometry,
while preserving dtype/accumulator/result boundary.

Evidence: `docs/evidence/packed-shared-prefill-ffn/`. To repeat, build with
`bench/run_check_packed_prefill_ffn_numerics.py --case combined` against paired
source/libraries, then use DS41_PACKED_SHARED_MXFP8=1,
DS41_PACKED_SHARED_ALL_COUNTS=1 and DS41_PACKED_SHARED_ROWS=512 or2048 with
`<binary> --numerics`. The same binary accepts the ordinary owner CLI
`<model.gguf> <checkpoint.sqlite> --four-cohort-envelope 2048` using the
committed ar-envelope-environment.json policy. Serialize compilation and each
run under the shared lock; use nonblocking lock acquisition for new windows.
