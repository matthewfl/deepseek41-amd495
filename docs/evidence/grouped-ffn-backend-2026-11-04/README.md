# Typed cohort static-two/three FFN candidate

Based on root122a2db (new Weights ABI), private prototype83a3fdf/d4a3cc4.
Automatic dispatch is scoped to already-tagged typed cohort localq8..q12 on
gfx1151. Untagged/legacy and localq1..q7 execution stay unchanged. The trusted
constructor remains responsible for owner admission; shape alone installs no tag.
No new config/environment flag, pool class, global sample-row bound, precision
change, expanded weight cache, host routing readback or graph-owner policy.

## Numeric and output ownership

GPU metadata processes active routes (maximum72), not all384 model experts. Only
the first occurrence of each valid compact expert may create a descriptor, and
only when its total count is exactly2 or3. It records source slots in ascending
route order. Shared atomic descriptor order is irrelevant to output ownership.
Each descriptor owns at least2 distinct routes; consequently at mostfloor(N/2)
<=36 descriptors exist. GU/down launch at mostfloor(N/2) group CTAs per output
tile, not384/4096 mostly-empty expert CTAs. Unused descriptors are invalid.

Templated C=2/3 IQ2 GU and Q2 down decode weights once outside their static
accumulator loops. Every query retains existing Q8_1 edges, integer arithmetic,
scale placement, F32 summation/reduction, activation and route weighting. Grouped
slots have fallbackID=-1; fallback GU returns BEFORE any hidden write, Q2 returns
before any weight read/output write. Counts1/>3 use one-query fallback exactly
once; native formats use the established six-pointer path. There is no doubled
FFN work or grouped-slot output rewrite. Shared combine and ALLN journal capture
remain after numeric execution, in their original row order.

## Realistic E384 pipeline evidence

D5120/H2304, four disjoint topics, six stable experts per stream, all384 expert
slots present, only24 selected payloads resident and other pointers null (48
resident in the partial-overlap case). Every payload is separately owned.

|case|wide ms|grouped ms|speedup|
|---|---:|---:|---:|
|compact2222|2.923400|2.376881|1.230x|
|compact3222|3.418681|2.648160|1.291x|
|compact3322|3.749121|2.815720|1.331x|
|compact3332|4.116761|2.957601|1.392x|
|compact3333|4.492640|3.038800|1.478x|
|mixed2222|3.216240|2.681200|1.200x|
|mixed3333|4.785640|3.520280|1.359x|
|partial mixed:32x1+8x2+8x3|5.034400|4.444720|1.133x|
|native3333|9.406600|9.378000|1.003x|

Nine alternating samples, discard first2, median7, full metadata+quantization+
GU+activation+down+fallback/native cost included. No component timings inferred.
All9 are bitwise exact against current wide and independentq1, finite, invalid
route exact, canary intact, and each compact route owns exactly one output slot.
Synthetic per-layer savings do not establish serving TPS or full-model gain.

## Actual GGML operator and capture

The actual production ds41-adaptive-ffn.cu is compiled with private symbol names
against matching root122a2db GGML headers; backend shared libraries are untouched.
The fixture does not link Weights/runtime, so cannot exercise a mismatched
Weights ABI. D5120/H2304/E384, two native experts, allq8/9/10/11/12:

- Bitwise q1 and split5+(N-5) operator equality, finite outputs, nonzero shared
  output, zero weights and masked invalid route equality.
- Cadence1/3, four distinct scheduler identities, ALLN complete images match
  independent CPU journal oracle (counts/native counts, records, identities,
  positions, epochs, payloads and sequence). Legacyfive-row/N-1 images match.
- Capture actual operator into HIPgraph, instantiate, restore journals and replay
  twice per cadence. All outputs and every image byte match uncaptured result.
- Image and declared scratch views both have256B prefix/suffix canaries intact.
- Missing/malformed tags, owner spans/images/tails, first-row overflow and old
  undersized scratch are rejected. Actual buft delta assertions pass.
- GGML pool planner is complete with zero extra pool charge for this graph.

This proves operator capture, not full engine replay cache/signature admission.
That paired-archive full graph test remains root/graph agent responsibility.

## Complete scratch/producer proof

The only new storage is appended to declared src5:36 descriptors x20bytes plus
72 fallback IDs x4bytes =1008bytes, independent of total expert count. The old
wide working buffers and expanded/contribution offsets are unchanged. Layout
is aligned at256bytes; this geometry's previous scratch ends at256bytes.
Support checks use shared ggml_ds41_ffn_cohort_scratch_bytes; the trusted
constructor in ggml.c uses the SAME helper for live and no-payload metadata
graphs. No additional node, transport/memo owner or ctx.pool allocation exists.
Other devices conservatively size the extra scratch but retain native dispatch.

Actual native buft returns F32nbytes and has128byte alignment; allocator rounds
tensor charges to128bytes. Each changed src5 therefore adds exactly1024bytes.
The CPU test exhausts all supported dimension/intermediate/route/row combinations
and asserts localq1..q7 unchanged and q8..q12 raw+1008/aligned+1024. Actual GPU
buft allocation-size queries independently confirm1024 for eachq8..q12.

Conservative producer bound (even if all40 layer scratch owners overlap):

```text
old complete-wide mandatory                  4522680320
minus conservative kernel union               364777472
old wide nonkernel bound                     4157902848
new src5 sum upper bound:40*1024                   40960
new wide nonkernel upper bound               4157943808
retired legacy verifier nonkernel envelope   4191576064
remaining envelope slack                       33632256
```

The baseline constants come from the existing steady-cohort complete workspace
metadata and its conservative kernel union, also supplied by root. Thus the
retired-verifier envelope still dominates every changed producer. No full3108
metadata sweep or floor increase is required for this monotone src5-only change;
normal startup still independently sizes and physically admits its actual graph.

Production q8..q12 scratch sizes including grouping:5122800,5763056,6403312,
7043568,7683824bytes. Backend rejects the previous scratch size.

## Reproduce

CPU proof:
```sh
c++ -O2 -UNDEBUG -std=c++20 -Iruntime/deps/llama.cpp/ggml/src \
 tests/runtime/check_grouped_ffn_scratch.cpp -o /tmp/check-grouped-ffn-scratch
/tmp/check-grouped-ffn-scratch
```

HIP sources compile with hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151
-std=c++20 and include ggml/src plus ggml/include. Compile
cohort_ffn_backend_private.cu and check_cohort_ffn_backend.cu to separate objects,
then link against matching libggml/libggml-base/libggml-hip with both library
directories/rpaths. Do not leave -xhip active for object linking.
The standalone screen_grouped_ffn.cu builds directly with the same flags;
its historical explicit opt-in spelling is --fixed-three. Run ONLY after root
GPU authorization under flock -w120 ~/.cache/ds41-gpu.lock timeout90s.
Accepted runs exited0, shared lock released promptly; no full model loaded.

Maintained runner (compile-only unless --run is explicitly passed):
```sh
python3 tests/runtime/run_grouped_ffn_backend.py \
 --lib-dir /path/to/matching/ggml/src \
 --output-dir /tmp/ds41-grouped-ffn --pipeline --run
```
The CPU proof is registered as CTest ds41-grouped_ffn_scratch.
