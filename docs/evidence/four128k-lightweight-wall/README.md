# Four fresh 128K streams: lightweight wall profile

The completed timer-instrumented run processed 524,288 fresh tokens in **914.457 seconds (573.333 aggregate TPS)**. All four prompts have 131,072 tokens, zero cached tokens and 2,048-row member chunks. The native process exited normally; launcher and controller both returned zero. This is not a new kernel speedup: the previous untraced control measured 571.497 TPS, only 0.32% lower, with a different timer-free binary and noninterleaved cache/adaptive state.

These are mutually exclusive owner-thread wall spans at existing synchronization boundaries, not isolated GPU kernel times. They must not be added to the older traced kernel-family table or used to rescale it.

|Phase|Seconds|HTTP wall fraction|Proportional 1000 TPS budget, seconds|
|---|---:|---:|---:|
|Cohort begin/setup|4.872|0.533%|2.793|
|Member prepare|494.064|54.028%|283.263|
|Packed graph build|0.057|0.006%|0.033|
|Packed graph allocation|0.127|0.014%|0.073|
|Packed FFN graph compute|386.477|42.263%|221.580|
|Member finish|23.924|2.616%|13.716|
|Packed graph retirement|0.152|0.017%|0.087|
|Member advance|0.101|0.011%|0.058|
|Other cohort step control|4.224|0.462%|2.422|
|Cohort cleanup|0.008|0.001%|0.005|
|Between-call scheduler/other gap|0.138|0.015%|0.079|
|HTTP time outside cohort residency|0.313|0.034%|0.179|

The proportional budget is accounting, not a feasibility forecast. Reaching 1000 TPS requires saving **390.169 seconds**, a **1.745x** overall improvement. Even eliminating the entire packed FFN graph (386.477 seconds, including shared FFN) would narrowly miss the target with every other phase unchanged. Improving only preparation would require **4.755x** its present speed. Halving preparation and packed compute together would yield approximately **1105.7 TPS**; that is a conditional bound, not a demonstrated implementation.

Graph construction/allocation, retirement, scheduling gaps and HTTP overhead are too small to be a primary strategy. Preparation contains substantial GPU work; its name does not mean CPU setup or disk I/O. The next source audit must map its independent per-member matrix operations and attention dependencies, then test whether batching those operations can improve weight reuse without changing activation precision or adaptive authority. Existing shared/routed overlap and compact GU negative controls remain relevant and must not be rediscovered.

The complete cohort has 2,560 steps, 1,305 packed graphs, 10,240 prepare calls, 5,220 finish calls and zero Engram not-ready yields. Timing accounting closes, including setup, cleanup, scheduler gaps and time outside cohort residency. No new GPU synchronization or events were introduced by the timers.

The first offline analyzer failed because the initial metrics snapshot lacked an owner observation. That failed receipt is retained. Recovery preserves the journal delta as unavailable rather than inventing a zero baseline; final owner observations are not a measured run delta. Prompt hashes, configuration bytes, frozen runtime hashes, accepted fresh counts and complete phase accounting were validated independently. Missing journal baseline does not invalidate the measured wall, but limits adaptive-route comparisons.

Raw artifact: `/home/llm-server/ds41-benchmarks/prefill1000/four128k-lightweight-wall-v1`. Original power mode and activation/adaptive policies were retained. No completion notification was sent: the 1000 TPS goal remains open.
