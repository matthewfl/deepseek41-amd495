# Routed down projection: next evidence gate

CPU/source/existing assembly only. No production edits/build/GPU. Current selector macrobenchmark must complete before assigning any new stage timings; its packed-compute counter does not isolate down.

## Established budget and closed controls

[Current logical-traffic census](../evidence/routed-ffn-traffic-current/README.md) uses the retained bfbfe642 full128K traced prefetch-copies run: compact down BIG80.782727s+SMALL22.110581s=102.893308s; native down BIG34.364765s+SMALL.240148s=34.604912s; total137.498220s versus GU239.395408s. Conditional63,653,952 nominal bulk routes give down1.501785PF/10.9222TF/s combined. Exact per-format full-run useful work remains missing; capacity grids are not active-CTA counts. These are **not** timings for the current untraced selector run.

The separate [current four-stage uniform fixture](../evidence/routed-ffn-current-bc393/README.md) reports compact down15.792TF/s/native14.817TF/s from matched counters/durations,336compact+48native experts eachQ128. Do not substitute these fixture rates for serving. Down gathers BF16 hidden across40compact/80native M tiles per route and writes F32 routed outputs; the logical-byte model is not DDR measurement.

- [Q2 register SSA](../evidence/q2-register-qualified/README.md), productiond39802f:169/107VGPR BIG/SMALL,36,864/27,648B LDS,private0/scratch0. It removed original40B private arrays/30static scratch operations. Requests fell16.844→10.085GB read and3.819→1.006GB write, but down improved1.062×/wholeFFN1.025×, not a large strategy. Direct vector-component bitcast was wrong; scalar-rvalue materialization is required.
- [Q2 actual ATT](../evidence/q2-register-att/README.md):84complete observed real waves,1152WMMA each for expert29Q2778; four pre-WMMA vmcnt sites follow scale-byte assembly. It is a copied q2_register_down helper in a specific codeobject, not automatically current production-symbol identity. LDS-fragment and WMMA dependency waits also remain; overlapping sampled-wave units are not global idle.
- [Scale-word repair](../evidence/q2-scale-packet/README.md) actually removes those four vmcnt sites, keeps all output bits and zero scratch,170/108VGPR. Down1.018× noisy/whole1.024×; **not integrated**. Repeating generic prefetch of those sites is closed.
- [Sorted intermediates/store calibration](../evidence/actual-sorted-and-store/README.md):down88.605→88.461ms; fullstage no material win. Store-only~5.62ms is not additive epilogue attribution because resource/body scope differs. This is the old pre-SSA control; do not blame current down on its obsolete scratch traffic.
- [Before-down attention overlap](../evidence/ffn-before-down-overlap/README.md):four-member delayed overlap regressed, exact outputs and same peak owners. No overlap mechanism qualified.

Q2 is affine `BF16(dall*scale_lo*q2 - dmin*scale_hi)`, with independent offset per16 weights. IQ2's three-magnitude/sign selector is not a drop-in. BIG down has64F32 accumulator words/thread, not GU128. No retained trace proves an untested substantial decoder/tile/occupancy change; wait counts alone do not authorize another variant. Native down uses its already-packetized FP4 loader,115/85VGPR,27,648/18,432B LDS,zero scratch. Native **GU** ATT does not provide native-down causality.

## Bounded offline normalization performed

Existing assembly only; the parser is the `functions()` definition in `bench/check_iq2_selector_integration_compile.py` (only that definition evaluated, not the script's subprocess/main body). It strips local function-number labels/comments, retaining instruction text/registers/immediates. Current qualified assembly is `~/.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.s`; source mmb.cu SHA2568a6ec8dde42a41fcd1900717ea7be7433d261800d10d37273b25a4d8885c11cd matches current root and selector worktree exactly. This is source/qualified-object provenance, not a new running-server device-text capture.

Against the preselector baseline `~/.cache/ds41-runs/selector-codebook-ffn-v1/mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.s`, **all normalized instruction text** is identical for nativeDOWNBIG, nativeGUBIG and compactQ2DOWNBIG. Exact normalized hashes:

|Function template|SHA256|Static entries / WMMA / waits / scratch|
|---|---|---|
|native_project<2,128,32,32>|b427b5c265571b3ea38b091fcd2de0aa25a3fd268298f901596c02c56a14968d|1906 /16 /123 /0|
|native_gate_up<128,32,32>|d0ab21ee0ee41a4e027fa0d44b8151fe0a6a0ecf76534446ffe08160e3037a20|6383 /32 /255 /0|
|mmb_routed_kernel<128,128,32,64,42,false>|ac1cebf334799d343846e52780dbbc22a462edf3eb06ca4bb68dd3a14fce2f1b|4271 /32 /261 /0|

NativeDOWNBIG's **entire1906-mnemonic sequence** also equals existing frozen bc393 disassembly `~/.cache/ds41-runs/routed-ffn-current-bc393/stage3.s` (16staticWMMA,123waits,98load instructions). This last comparison is opcode sequence only, not operand/relocation identity. The existing native-prefetch isolation gate independently reports only6PC-relative address additions changed for nativeDOWNBIG, with resolved constant targets equal (`native-raw-prefetch-production-isolated/gate.json`); selector integration then retains the complete normalized preselector function. These prevent incorrectly treating down as newly changed by GU prefetch/selector.

Retained older nativeGU disassembly `routed-ffn-current-bc393/stage2.s` has5380static entries/32WMMA/232waits; current prefetched GU6383/32/255 differs. Retained copied Q2 helper `actual-q2-register-dm-scalar/candidate-big.s` has3008entries/32WMMA/166waits, versus current generic production wrapper4271/32/261. It remains valuable mechanism evidence, but is not current-wrapper instruction identity. Counts include alternative paths and initial/loop/epilogue code; they are **not** dynamic ratios, cost predictions or proof of all-path activity.

## Exact remaining gap / smallest later capture

There is existing native-down **ISA and four-stage counter evidence**, but no identified complete-wave nativeDOWN ATT. NativeGU capture profiles two projections atK5120/BM64/64acc with routing-weighted BF16 hidden; native down is one projectionK2304/BM64/32acc writing F32. Q2 capture uses a different affine decoder and copied wrapper. Neither supplies native-down dependency attribution.

Do not request a generic full-FFN recapture or another scale-prefetch control. If the next completed macroprofile still makes native down consequential, the minimum new measurement is one filtered **native_project<2,128,32,32>** dispatch in the existing frozen complete-FFN fixture, with known real native q, exact hidden/final oracle and captured function-text/metadata identity. Preserve complete-wave/exit counts, native active/sentinel distinction and K2304 expected576WMMA/full wave (TM2×TN2×144). Classify packet/scale/level-table VMEM, operand LDS, WMMA and epilogue waits without summing them as wall fractions. SMALL/native-mix/full-run extrapolation stays out of scope. For compact down, use existing complete-wave Q2 evidence first; only a demonstrated current-wrapper-specific dependency gap would justify another capture.

No new structural down prototype is supported by this audit. Any later candidate needs an actual removed complete-operation cost and resource/lifetime budget; the137.5s historical down family cannot by itself explain the393s remaining whole-engine gap or be assigned unchanged to the new run.

## The proposed current-kernel capture is now complete

The [production Q2 BIG capture](../evidence/current-q2-big-production-att/README.md)
passed full output/restoration and frozen-code identity checks. Root independently
reproduced its entire integrity JSON: exact dispatch732/ordinal8, six complete
working waves ×1152WMMA, and complete sentinel waves. This closes the missing
current-generic-wrapper trace; do not schedule that capture again. Its dominant
scale-byte assembly waits match the dependency class already tested by the
scale-word control, without a new wall-time saving argument. Native DOWN remains
a different kernel and was not captured by this experiment.

Logical169VGPR and hardware-encoded224VGPR are distinct quantities. The next
CPU-only audit is the compiler's allocation rule and any relation to the
LDS occupancy limit; no register-descriptor patch or layout variant is authorized
by this trace. Wave stall fields remain overlapping raw units, not component
runtime or measured DDR saturation.
