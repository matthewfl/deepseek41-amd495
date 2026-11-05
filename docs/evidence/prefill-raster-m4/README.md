# GroupM4 bulk-FFN raster: not promoted

ONE precision-preserving schedule candidate, private backend only. Both8192 and
16384 mixed compact/native pipelines pass full cross-library output comparison,
normal GDB exit and raw HIP graph replay. No material general improvement was
demonstrated; no production activation or serving TPS claim is justified.

| Packed rows | Roster | Baseline ms | GroupM4 ms | Speedup |
|---:|---|---:|---:|---:|
|8192|uniform|238.679260|249.119232|0.9581|
|8192|common hot skew|333.241272|337.720642|0.9867|
|8192|disjoint96/stream|270.900543|267.552338|1.0125|
|16384|uniform|504.744202|493.983154|1.0218|
|16384|common hot skew|646.582886|606.989929|1.0652|
|16384|disjoint96/stream|511.595306|501.773987|1.0196|

These are model-free complete bulk pipeline event times (packing, routing,
compact/native GU/down and combine), not isolated GEMM time or server speed.
The maintained fixture also compares packed vs four independent owners and
prints both in the raw logs. Five alternating capture launches per mode discard
two warmups and report the median of three. Baseline/candidate are separate
processes against frozen paired libraries, so small differences may include
between-run clock/cache drift. Only one GroupM choice was tested; no geometry
sweep or autotune was performed. The6.5% hot result is not a general speedup.

## Mapping and safety

Existing grid has M fastest, with descriptor y encoding expert e and N tile jt.
Each expert's descriptors are contiguous and sorted by jt within its big/small
class. For m_tiles=Mceil/BM, n_tiles=ceil(expert_rows/BN):

```
linear = old_jt*m_tiles + old_m
first_m = 4 * (linear / (4*n_tiles))
width = min(4, m_tiles-first_m)
local = linear % (4*n_tiles)
new_m = first_m + local % width
new_jt = local / width
```

The last group uses its actual width. This partitions the same local expert
rectangle into complete groups and a shorter final group, giving a bijection.
If Ntiles1 or Mtiles≤4 the map is the identity and avoids the divisions. Expert
e remains unchanged, so no descriptor re-read or new inverse-map buffer is
needed. CPU tests additionally verify descriptorbase=y−old_jt plus new_jt still
names the same expert. UINT_MAX returns before formats/bounds/mapping; format
filtering also precedes mapping. Both compact GU/down and native GU/down use
exactly the same helper, independently with their actual BM/BN.

CPU proof:504 cases/139292 tiles, BM64/128 and BN64/128, ragged M and routed
counts, empty experts, large hot experts, skew, uniform counts, both descriptor
classes and11 UINT_MAX tail descriptors. Complete mapped tile sets equal the
independently constructed expected expert/M/N sets with no duplicates.

No arithmetic, reduction order, precision, geometry, descriptor producer,
workspace size, payload encoding or output address formula changes. Only tile
coordinates change. Actual full outputs compared503,316,480B at8192 and
1,006,632,960B at16384; results.json stores hashes. Both within-library
split/packed and cross-library comparisons are bit exact; replay NMSE=0.
The fixture does not include the separate journal-capture operator or qualify
production bank/resident invocation leases. Those are not claimed here.

## Resources and interpretation

Scoped eight runtime kernels retain their LDS/VGPR/private allocation counts.
Only small compact GU SGPR changes36→37; other scoped SGPR counts are unchanged.
Native GU's existing40B private segment remains40B, not a newly introduced
spill. Full resource extraction contains138 routed/native kernel entries per
backend; resources.json selects the eight exercised big/small projections.
No new global buffer is allocated.

At uniform8192,384experts×128rows/expert produce one BN128 descriptor per
expert, so the logical raster is the identity; a cache improvement is not
expected. At16384 the uniform count256 yields two N tiles. Hot experts offer
more N tiles/reuse, but GroupM also changes activation reuse. No cache-traffic
counter was collected; do not infer cache behavior solely from these times.

AMD's [RDNA GEMM article](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html)
provides the grouped-raster motivation and reports a larger gain on a different
FP16 GEMM. Its benchmark uses FP16 accumulation and a dense square matrix;
that result is not transferable to this F32-accumulating mixed quantized FFN.
Earlier repository swizzle tests15429af/5a1ccc5 addressed decode q1–5 selected
routes, not this bulk per-expert descriptor rectangle.

## Reproduction and artifacts

```
python3 bench/screen_bulk_raster.py \
 --build /home/llm-server/ds41-adaptive-runtime/build/server \
 --output /home/llm-server/.cache/ds41-runs/prefill-raster-m4 \
 --payload-dir /home/llm-server/.cache/ds41-runs/prefill-native-big-payloads --run
```

The runner acquires the shared GPU lock nonblocking, freezes paired GGML
libraries, builds one private mmb.cu with DS41_BULK_RASTER_M4, then compiles the
maintained four-chunk fixture for2048/4096 rows/member and48 native experts.
No main artifact is modified. build.json records exact compile/link commands,
source hashes and both backend hashes. Baseline has the production qualified
flags; candidate adds only the raster definition. Public/native expert payloads
are unchanged. Session43642 exited0 and released the lock before the next agent.

LLVM resource extraction reads .hip_fatbin from baseline mmb.cu.o and private
mmb-raster.o, unbundles gfx1151, then uses llvm-readobj --notes. Full notes and
code objects remain in the output directory. The compile-time macro is absent
from production build configuration; no new runtime flag was introduced.

Main retains only experimental evidence and the reviewable patch. Candidate
source and its CPU/private-build/pipeline runners remain on
`perf/bulk-raster-m4`, commit992720b. No raster macro or backend change is
activated in production.
