# Same-binary trace: real interval overlap, substantial interference

Capture10762 exited0, every numerical/source/refund check passed again. No recompile, new flag variant, model load or power/clock change. SDK7.14 kernel+HIPAPI+memory-copy trace; these instrumented durations are NOT the untraced benchmark result. Raw CSVs are gzip-preserved; plan pins the same binary hash. Parent's Perfetto export: ~/.cache/ds41-runs/ffn-current-fused64-overlap/trace/kernel-timeline.perfetto.json (1821kernel intervals, not hardware co-residency).

Reproduce offline: `python3 bench/analyze_ffn_fused64_overlap.py docs/evidence/ffn-current-fused64-overlap/trace --output /tmp/overlap-analysis.json`. Analyzer accepts compressed CSVs and enforces exact call ordering/signatures before attribution.

## Integrity and phase mapping

1821kernels close to15FFN×101 +42attention×7 +12setup kernels. All15FFN calls have identical full names/grid/workgroup sequences and end with4capture-slice kernels. All42attention calls have identical7-kernel sequences, including current integrated fused64 consumer plus inverseRoPE. Every timed WINDOW reports1packet, agreeing with source loop counts. Serial timed groups have zero cross-stream kernel intersection; every concurrent group has positive intersection. Each packet closes exactly: union(A,B)=union(A)+union(B)−intersection(A,B).

**Classify by Stream_Id, not a fixed Queue_Id.** FFN stream1 uses queue1 for303kernels then queue2 for1212. Attention stream2 uses queue2 for84kernels then queue3 for210. Queue2 therefore contains both roles at different times. Stream0/3 contain setup. No same-WGP co-residency, physicalDDR use or CPU-idle inference follows from timestamps.

## Four-attention packet, instrumented means in ms

| Measure | Serial | Concurrent |
|---|---:|---:|
| FFN kernel span |330.088152|412.960248|
| Four-attention kernel span |87.184216|173.182464|
| FFN kernel union |329.781250|412.541028|
| Attention kernel union |87.113377|173.100996|
| Cross-stream kernel intersection |0|172.736996|
| Combined kernel union |416.894627|412.905029|
| Packet kernel span |417.282728|412.960248|
| Span uncovered by these kernels |0.388102|0.055219|

The concurrent attention packet starts0.55–0.67ms afterFFN and ends entirely insideFFN. Nearly all173.1ms of its kernel union overlapsFFN, yet both operands slow. The resulting instrumented packet saves only4.322ms of span. This is not a replacement for the prior untraced ~24.434ms/1.0647× result.

| Disjoint FFN component kernel sums | Serial | Concurrent | Concurrent/serial |
|---|---:|---:|---:|
| Router GEMMs |2.371940|4.751119|2.003×|
| Shared3GEMMs |25.936739|52.334958|2.018×|
| Shared conversion/SwiGLU |6.365420|10.752020|1.689×|
| Compact GU |136.869537|168.650335|1.232×|
| Native GU |33.255439|32.435440|0.975×|
| Compact down |75.823578|76.383678|1.007×|
| Native down |18.880040|18.871820|1.000×|

Remaining partition categories and exact positions are in analysis.json; all categories close toFFN kernel union. Attention consumer67.497739→139.332557ms (2.064×);Qpack6.968738→14.608440ms; inverseRoPE9.192080→10.002800ms. Concurrent attention intersects52.293649ms of sharedGEMMs and72.625283ms of compactGU, but **zero** nativeGU/down or compactdown intervals. Therefore unchanged later-stage times do not establish that those stages are intrinsically complementary.

One-attention packet also closes: concurrent intersection27.440586ms, whileFFN span337.947601→363.447024ms andattention22.382878→27.615330ms. Overlap is genuine at the interval level; interference largely cancels it. No universal optimality or full-PREP negative claim: dense/indexer/HC/Engram remain excluded, and this is one synthetic19.18%-native routing distribution.

No further scheduling control was executed. Any down-only phase pairing requires a separately reviewed whole-packet experiment, not an inference from the absence of overlap above.
