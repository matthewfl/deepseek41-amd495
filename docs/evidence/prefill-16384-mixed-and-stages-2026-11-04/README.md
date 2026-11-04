# Current mixed16384 bulk baseline and8192 stage attribution

Operator-only, not serving admission/TPS. Actual dimensionsE384/D5120/H2304/R6;48authenticnative format4 experts and336deterministiccompact format16. Same official layer0 six-address payloads/sourcepolicy as `../prefill-native-big-2026-11-04/`. Current kernels unchanged, no extraGU intermediate storage in16384baseline. Frozen paired baseline libraries are `/home/llm-server/.cache/ds41-runs/prefill-native-split/baseline/lib`, from the immediately preceding native-split A/B. Production member-size admission remains2048.

|routing|four4096 ms|packed16384 ms|batch gain|routes/expert packed|
|---|---:|---:|---:|---|
|uniform|644.725952|475.644867|1.3555x|256each|
|common hot skew|865.002625|611.909485|1.4136x|112–684|
|disjoint stream96|511.109070|527.403564|0.9691x|256each|

All full outputs split/packed and replaychecks bitwise identical,NMSE/maxabs0. Median5 after2warmups; wholeactualGGMLoperator+input/ID/routing/sharedpacking+outputscatter HIP captured. Graph-owned tensorbuffer9,533,447,168B; packedbaseFFN scratch3,255,575,600B; each4096scratch813,898,544B; allfour3,255,594,176B. Kernelproviderpool0. Weights:compact3,822,059,520B plusnative902,430,720B. Allocation is fixture-only, not a4096production-memory proof. Current BN128 still decodes weights twice for each256-route uniform expert. Compared prior8192 packed235.884/354.541/269.193ms, uniform/disjoint approximatelylinear; hot throughput improves~1.159x. Comparisons across runs are descriptive, not controlled geometryA/B.

Reproduce baseline (runner390e90c, sharedGPUlock handledinternally):

```sh
python3 bench/run_prefill_ffn_four_chunks.py --lib-dir /home/llm-server/.cache/ds41-runs/prefill-native-split/baseline/lib --output-dir /home/llm-server/.cache/ds41-runs/prefill-current-16384 --member-rows 4096 --native-experts 48 --native-payload-dir /home/llm-server/.cache/ds41-runs/prefill-native-big-payloads --run
```

## Existing mixed8192 selected-region SDK trace

One existing immutable8192executable, no recompile/model load. Six regions (split+packed, three rosters), ROCmSDK7.14.0. Exact command/environment script adjacent. SDK diagnostic timings differ from uninstrumented medians; do not use them as serving or controlledA/B throughput. That executable has explicit extraGU scratch from previous split-native fixture, but baseline kernel leaves itunused. No outputdump during trace. Direct ROCTX controls only, GGMLROCTXcallbacks unset. SharedGPUflock held for whole process and immediately released, then attentionagent notified.

|packed8192 family ms|uniform|hot skew|disjoint|
|---|---:|---:|---:|
|compactGU|133.450|117.544|130.022|
|compactdown|79.628|72.550|78.233|
|nativeGU|34.915|95.424|33.763|
|nativedown|16.228|42.912|15.743|
|input BF16/FP8|2.716|2.657|2.636|
|nativehidden FP8|2.613|3.993|2.907|
|grouping|4.228|4.037|4.242|
|combine|12.020|11.070|11.200|
|inputpacking|6.226|6.217|6.225|
|outputscatter|1.545|1.543|1.547|
|markerwall|293.757|358.100|286.691|

Families include their mixed-format masking/emptydescriptor work, not a claim every launched tile does useful math. Native kernels are legitimate active work on48resident nativeexperts. Compact GU/down dominateuniform; nativeGU/down~39%hot wall. Conversion savings alone cannot address requestedmajor gain. Raw dispatch/resources/markers and analyzer output preserved; no customtuning or additional variant tested.
