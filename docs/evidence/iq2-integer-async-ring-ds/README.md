# Integer protocol: actual DS payload lowering qualified

One mechanical source change: remove `volatile` from the declared shared payload array. Workgroup-scope atomic acquire/release, arrival release-sequence→leader acquire→ready release transitivity, explicit LGKM/compiler drains, geometry, test patterns/delays/tails/replays and bounded abort are unchanged. Original functional FLAT pass164507e2 and frozen artifacts remain valid and separately documented.

Session76457 compile/resource/GDB terminal0 under exclusiveflock. ISA now has nativeDS payload loads/stores (including vector128bit), DS counters, zero FLATload/store and exactly one common initialization barrier. Codeobject54VGPR/0private/0SGPRspill/0VGPRspill, noactualscratch;61,484B LDS. This is not the fullmath resource or achieved-residency gate.

SAME five tails1/17/64/127/128, variedproducer/consumerdelays,256CTAs×160packets×3banks×3back-to-backgraphreplays allPASS fullpayload checks, independent CPU closed-form thread sums,160completions forALL384threads and exactfinalgenerationcounts. Inactivewavesretireallstages. Checksums match original FLATpass exactly. Cooperativeabort exits allthreads inall256CTAs with onlytheinjectedabortbit/no timeout. No GEMM/model/timing claim; no fullmathGPU executed. Lock released and parent/graphagent notified.
