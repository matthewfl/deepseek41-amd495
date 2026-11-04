# Reject split-native BF16 GU as a major prefill improvement

One candidate chosen upfront: split native format4 gate/up into existing BF16 `ds41_bulk_native_project<0/1>`; compact format16 fusedGU unchanged. Inputconversion/grouping/descriptors/down/nativehiddenquant/combine unchanged. Separate activation exactly retains native BF16G/U rounding, clamp, SiLU*up*routing, BF16hidden. No weight/activation precision change, new weight format, expanded weight cache, or production edits.

Actual E384,D5120,H2304,R6; four2048-row owners versus packed8192;48officialnative experts and336deterministiccompact experts. Native payload+scale provenance is the same official layer0 six-address extraction documented in `../prefill-native-big-2026-11-04/`. Identical weights/activations/routing/shared inputs across both private libraries. Includes input/ID/routing/shared packing, sorting/grouping, GU+activation+down, combine and outputscatter, HIP captured/replayed. One immutable executable uses baseline then candidate viaLD_LIBRARY_PATH; its path remains `baseline/benchmark` in BOTH processes. There was no repeat/retry after test started. First wrapper stopped before compilation because of nonexistent optionalCPUlibsubdirectory; removed redundantcopy (CPUlibrary is included by rootlibglob).

|routing|baseline split4x2048 ms|candidate split ms|baseline packed8192 ms|candidate packed ms|packed baseline/candidate|
|---|---:|---:|---:|---:|---:|
|uniform|496.397034|520.948425|235.883682|239.559677|0.985x|
|common hot skew|580.044373|552.308350|354.541290|325.393158|1.090x|
|disjoint stream96|253.301071|265.640930|269.192535|275.120026|0.978x|

Median5 after2warmups, exclusive sharedGPU flock spanning compilation and alltimings. One baselineprocess then one candidateprocess; no fine-grained crossprocess clock-control claim. All split/packed comparisons and replaychecks are bitwise exact, NMSE/maxabs0. Direct `cmp` of all three full output matrices503,316,480bytes across private libraries returned0, commonSHA256 `73837d4ba19ba6084ffb732a1287e98a194d4af4c31f7dba3d8b56c719bd2c96`.

Exact compiled big native projection0/1:102VGPR,27,648bytesLDS,zero scratch/spills; small70VGPR/18,432bytesLDS. Activation13VGPR/noLDS/no scratch. Compared to paired current fused nativebig152VGPR/36,864bytesLDS, resources improve as predicted, but this does not establish useful whole-pipeline occupancy gains. Captured nodes packed38→41, split52→64.

Two F32 route-major GU buffers require extra905,969,664bytes perpacked8192 operator, supplied explicitly by fixture graph-owned src5 storage; fourindependent calls collectively need the same extra bytes. BOTH libraries use the same expanded scratch allocation, baseline ignores it. Existing printed `combined_scratch`/`split_scratch` fields retain base layout sizes; `EXTRA_NATIVE_GU` separately prints addedowner. Total allocated testtensor buffer6,578,688,000bytes includes split+packed owners and other test inputs/outputs. Intermediate gate/up writes+reads add approximately1.812GB logicaltraffic perpacked call. No production workspace proof/admission change is made.

Reject as requested major>=1.5x opportunity: modest skew-only gain does not justify scratch/complexity; uniform/disjoint do not improve. This is a synthetic operator result, not servingTPS or a global bandwidth cap. No further tuning/variants follow.

Source checkpoint `ecbef2b`; run script, buildmanifest, resource JSON and rawlogs adjacent. The buildmanifest records exact fiveDS41flags, complete privatecompile/link command and source/object/library hashes. No model/server load. No mainlibrary mutation. GPU lock released after terminal0, attentionagent notified before further work.
