# Routed FFN: current-path logical payload and coverage

CPU/offline only; no kernel change/build/GPU. `bench/analyze_routed_ffn_traffic_current.py` streams the existing full128K **prefetch-copies** trace (bfbfe642 production snapshot, native packet path), sorts the selected dispatch IDs (CSV is not dispatch-ordered), verifies13 dispatch classes/operator, one agent/stream, template types, M-grid and descriptor-capacity geometry. Frozen source, DSO, CSV, analysis and85 separate histogram hashes are retained in receipt.json. This is not the new573TPS untraced macroprofile; its timings cannot be assigned to the latter.

The trace proves1,305 complete bulk operators,10,608,992 token-layer rows, and63,653,952 **nominal** routed rows (six/token). This is a much stronger denominator than the old journal proxy, but does not prove per-class valid/active payload counts. Exact per-format matrix traffic remains unavailable: BIG/SMALL gridY is **reserved descriptor capacity**, including sentinel and wrongformat returns. No launched-capacity CTA is counted as an active weight read. No uniform48native/336compact proxy is used.

## Matching full-run durations and what bytes are known

|Stage|Summed kernel seconds|Logical payload supported by trace/source|
|---|---:|---|
|Input conversion/FP8 prep|4.618418|217.272GB F32 read +217.272GB two BF16 writes =434.544GB;94.089 logicalGB/s|
|Routing/grouping|5.959454|Bytes unassigned; no invented gather buffer|
|Descriptor construction|.015209|Bytes unassigned|
|Compact GU BIG / SMALL|145.893977 /37.030436|Format-specific exact bytes/FLOPs unavailable|
|Native GU BIG / SMALL|56.229413 /.241583|Format-specific exact bytes/FLOPs unavailable|
|Native hidden FP8 edge|5.716393|0..586.635GB read+write conditional on native route count|
|Compact down BIG / SMALL|80.782727 /22.110581|Format-specific exact bytes/FLOPs unavailable|
|Native down BIG / SMALL|34.364765 /.240148|Format-specific exact bytes/FLOPs unavailable|
|Combine|15.601921|217.272GB shared read +217.272GB output write **known partial**; routed read is conditional up to1.303633TB.27.852GB/s is the known-partial rate, not whole combine bandwidth|

Sum408.805023s includes all13 source classes. Input and combine fixed counts use the actual D*T grid and element count (D5120 is256-aligned), not padded grid estimates. In-kernel GU activation gather and down hidden gather are counted in the formulas below; there is no separate dense activation-gather allocation in this production operator. Routing metadata preprocessing is different work.

## Per-roster formulas (valid complete payloads)

D5120,H2304,R6,E384,threshold65. For expert q>0, B=128 ifq>=65 else64; n=ceil(q/B). Unique **encoded payload** read once per N tile is compact GU6,082,560*n and down3,870,720*n bytes; native GU12,533,760*n/down6,266,880*n. This explicitly repeats weights across N tiles; it is not expert-once or actual emitted load-request traffic. IQ2 code/scale replication, Q2 headers and global grid/sign lookups can add source loads beyond this representation-level term. Compiler coalescing/reuse and cachelines make instruction requests a different domain again.

GU input BF16 reads=2D*q*(H/BM), with BM128 compactBIG, BM64 compactSMALL/native. Down hidden BF16 reads=2H*q*(D/BM), BM128compact/BM64native. Thus **per useful route** these reads are184,320B compactBIGGU,368,640B compactSMALL/nativeGU,184,320B compactdown,368,640B nativedown. GU writes2H=4,608B; down writes4D=20,480B. Native hidden adds2H read+2H write. Combine routed read adds4D/valid nonzero route, plus8D bytes/token for shared read/output write; input prep adds8D bytes/token. IDs/routing/formats/pointers/bounds/descriptor/table loads, LDS and compiler scratch are explicitly outside these main-tensor totals.

Useful dot FLOPs/route: GU4DH=47,185,920; down2DH=23,592,960. Issued WMMA replaces q with16ceil(q/16), not Bceil(q/B). The representation/activation precision and fused GU BF16 hidden edge are unchanged.

### Full-run conditional bounds, not an exact census

Assume all nominal routes are valid/nonzero and all active payloads complete. Sum active tile counts obeys `sum ceil(q/B) >= ceil(sumq/128)` and `<= floor(sumq/128)+E` percall (SMALL q<=64 contributes at most1). Taking the smaller compact payload for the lower bound and larger native payload for the upper gives encoded-weight interval4.950..18.770TB, without guessing the format roster. GU input and down hidden each11.733..23.465TB; repeated M-tile activation/hidden reads dominate these main-operand bounds. They are reusable data, **not compulsory DDR bytes**.

|Combined matrix family|Seconds|Conditional useful PF / TF/s|Main logical payload TB|Useful FLOPs/logical byte|
|---|---:|---:|---:|---:|
|GU compact+native|239.395408|3.003570 /12.5465|15.051..36.272|82.81..199.56|
|Down compact+native|137.498220|1.501785 /10.9222|14.961..31.026|48.40..100.38|

Including fixed prep, native-hidden range and nonzero-route combine, total main payload32.185..70.057TB,505,623..1,100,597B/useful route or3.034..6.604MB/token-layer; useful total4.505355PF gives64.31..139.98FLOPs/logical byte. These are conservative **representation-level logical bounds under stated conditions**, not a bound on hardware requests or DDR. GU corresponding conditional logical62.87..151.52GB/s/down108.81..225.64GB/s use exactly their matching summed durations. Do not compare those to245GB/s and infer memory utilization. Exact per-format FLOPs/rates stay null.

## Separate85-hist sample: what dominates

The selected histograms belong to another diagnostic run, not these1,305 calls. No durations are joined/extrapolated. The analyzer validates format4/16, nonnegative q, sumq=tokens*6 and computes exact conditional per-roster main-payload formulas. Sample compact GU:231.423GB encoded-per-Ntile +582.564GB repeated input +13.237GB output; compact down147.269GB encoded +529.497GB repeated hidden +58.833GB output. Native GU83.538+300.738+3.759GB; native down41.769+300.738+16.708GB. Corresponding main bytes/route and intensity: compactGU287,960B/163.86FLOP/B; compactdown256,065B/92.14; nativeGU475,647B/99.20; nativedown440,319B/53.58.

These identify repeated **operand delivery** as the largest main-payload term, not proven external-memory bottleneck: the same activation is reread across18/36 GU M tiles and hidden across40/80 down M tiles, with potential cache reuse. Compulsory unique tensors are input/hidden/output at their precision edges; encoded weights repeat across N descriptors and may also hit cache. Existing weight/activation address-alias controls already show much smaller timing benefit than request reductions; this accounting alone does not justify another prefetch/alias/tile variant.

## Minimum missing census

For every bulk call, retain bounded metadata at the existing completed/capture boundary: operator key(layer,position,member slices),tokens,threshold, leased formats[384],bounds[385], and complete-payload-presence bits. For exact combine routed reads also record zero-route membership/count. These are absent from the retained full trace; the85 selected files do not fill the gap. All-call census would allow exact stage representation-level totals and issued useful/padded dot counts. It still would not establish DDR traffic or reproduce literal load duplication without instruction/counter analysis. No new capture hook is implemented.

Reproduce:

```sh
python3 bench/analyze_routed_ffn_traffic_current.py --selftest
python3 bench/analyze_routed_ffn_traffic_current.py \
 /home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1 \
 --histograms /home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1/route-histograms \
 --output /tmp/routed-ffn-current.json
```

Source anchors: `mmb-ds41-bulk.cuh` input/native_hidden/combine and dispatch function; `ggml-ds41-bulk.h` exact workspace descriptor capacity; `mmb.cu` routed wrapper guards, IQ2/Q2 prefetch and xrow/drow operand loops. Frozen-source hashes are read from the snapshot's exact git revision, not silently taken from an older worktree.
