# Counter availability trial

Two bounded startup trials on2026-11-04 returned134 before kernel execution. Normal library ordering initialized HSA1.18; explicitly prepending the installed SDK libraries initialized HSA1.21. Both aborted with `aqlprofile API table load failed: HSA_STATUS_ERROR: A generic error has occurred.` The provider library exists, links cleanly and contains a gfx115x factory. This is not evidence of a rejected counter name, permissions cause, or kernel bottleneck. No counter groups were attempted afterward. No production files changed.

`retry.sh` records the exact second command; logs preserve both failures. The existing frozen8192-row mixed bulk fixture selected graph-replayed compact GU dispatches using SDK pause/resume markers. No weights/model initialization or compilation was added. Shared GPU flock released on both exits. Installed SDK lacks the `rocprofv3-avail` helper, so wrapper `--list-avail` is independently unavailable.

Next step is a working matching AQL provider, then bounded SQ/VALU/LDS/GL2C groups; duration traces alone cannot separate codec cost from LDS stalls or cache traffic.


## Resolved provider and actual counter receipt

The requested dynamic-library name is unversioned `libhsa-amd-aqlprofile64.so` (local HSA header macro and SDK binary); the overlay contained only `.so.1`. A private symlink in the evidence artifact's `provider` directory, prepended to LD_LIBRARY_PATH, fixed the issue. No root access, permission change, system package or SDK mutation was needed. Availability session29357 and four-group session85316 all returned0; shared flock released. Exact scripts are retained; recreate the private symlink to the existing SDK `.so.1` before using them. Earlier failure interpretation is superseded by this successful test.

One frozen8192-row mixed pipeline, actual graph replay, native48/compact336, three rosters. Filter selects ONLY big compact GU `mmb_routed_glu_kernel<128,128,32,64,48,true>`. Each roster emits four split-member dispatches then one packed dispatch: rows4,9,14 in each parsed pass correspond to uniform, common-hot and disjoint packed. Matching is by identical kernel/ordinal/grid and source marker order across separate runs, NOT by equal timestamps or arbitrary summed replays. Uniform split big dispatches are guard-only (32-row per-expert groups use small kernel); their zero VALU/LDS counters are expected and excluded. Hot also has meaningful small-GU work NOT covered here. No whole-pipeline bottleneck is inferred from big GU alone.

| Packed big GU | Uniform | Common hot | Disjoint |
|---|---:|---:|---:|
| VALU instructions |3366862848|1428958962|3366862848|
| LDS instructions |296497152|122563584|296497152|
| Bank-conflict/indexed-active cycles |0.2421%|0.2191%|0.2421%|
| LDS-wait/any-issue-wait wave-cycle ratio |0.2990%|0.3740%|0.2955%|
| GL2C hit/(hit+miss) |58.35%|64.13%|58.54%|
| EA size-bin read bytes |10029538944|3500235776|10159631744|
| Corresponding size-bin pass duration |113.366ms|44.219ms|116.053ms|

SDK definitions describe wait counters as wave-cycles in units of4cycles, not wall-time fractions. Bank ratio uses the SDK's own derived expression. EA bytes are sum(32/64/96/128-byte request-bin counters × size); they represent reported request traffic, not independently calibrated DRAM bytes. Separate-pass durations are perturbed and MUST NOT replace normal uninstrumented pipeline A/B timings. SDK reports LDS55296B, scratch0, allocatedVGPR256 for this kernel.

Actionable result: large bank-conflict removal is NOT supported (about0.24% of indexed-LDS active cycles). LDS issue wait is also a small component of recorded any-issue wait; this does not eliminate LDS bandwidth or barriers as contributors. Big uniform compact GU has48384 useful waves ×5120 known WMMA/wave =247726080 wave WMMA instructions; about13.59 counted VALU instructions per known WMMA, with instruction-class overlap unspecified. This is not a codec attribution: integer address/decode/packing and WMMA classification require ISA-correlated counting. Reported EA traffic is about10GB versus approximately2.044GB unique IQ2 gate+up weights, consistent with repeated payload/activation reads/cache misses, but GroupM4 raster already failed to provide a general material gain. No measured2× gain is claimed. Next discriminating measurement should add specific instruction-class/VMEM-wait counters where available and an ISA dynamic-count breakdown before implementing another geometry change or BF16 expansion control.

## Useful-throughput and tile-padding audit

Uniform big compact GU useful work is6048CTAs×8waves×5120WMMA/wave×8192FLOP =2029372047360FLOP (2.029372TFLOP). Its113.365840ms counter-pass duration corresponds to17.90TF/s useful work, not5TF/s. This is perturbed timing, not an uninstrumented GU measurement. The frozen fixture records uninstrumented HIP events for the ENTIRE packed pipeline only:238.679260ms at8192rows and504.744202ms at16384rows. All routed gate/up/down useful dot work is6×5120×2304×6×rows:3.478923509760TFLOP/6.957847019520TFLOP, giving14.576/13.785TF/s over those full pipeline events. These rates include native/compact codec work and packing/combine/scatter time; shared FFN is supplied as precomputed input and is NOT part of this bulk work. Thus5TF/s is not a description of these large synthetic uniform cases. Unprofiled GU-only latency is unavailable in this binary; do not call trace-only or counter-pass duration unprofiled.

Current production policy uses threshold65 (`ggml-ds41-bulk.h`); frozen raster/counter baseline used128. This changes the big/small geometry for65..127routes, though both policies pad these counts to128rows. For current policy and an actual roster with expert counts n_e, exact N-padding factor is sum_e P(n_e)/sum_e n_e, where P(0)=0, P(n)=64 for1..64, and P(n)=128ceil(n/128) for n>=65. Compute this separately performat if reporting compact/native rates; M dimensions2304 and5120 divide the selected64/128tiles exactly. Descriptor capacity includes UINTMAX tails, which launch guard-only CTAs but no WMMA and must not enter useful-flop numerator.

For perfectly balanced384expert/6routes cohorts, total4096/8192/16384rows give64/128/256rows per expert and N-padding factor1 at all three sizes. Therefore bigger chunks do not necessarily eliminate padding. Under an explicitly hypothetical IID uniform distinct6-of384 routing model, each expert's count is Binomial(totalrows,6/384), producing expected padded/valid factors1.46682/1.47651/1.24169 at4096/8192/16384. These are an analytic toy-roster expectation, NOT measured model routing. They show a tile-boundary effect: doubling4096→8192 need not improve padding; doubling8192→16384 can. Learned hot/skew routing and changing native fractions must use actual per-expert counts; min/max or committed aggregates alone cannot reconstruct padding. Actual model FFN useful throughput must also respect causal-plan effective rows rather than multiplying every token by40full layers.
