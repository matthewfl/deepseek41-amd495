# Routed FFN four-stage bandwidth/work budget: plans only

One existing frozen mixed pipeline GCEA pass, no compilation/model startup. `counter-plan.json` selects four exact BIG kernel specializations, iteration5 of EACH expected to be packed-uniform8192 after four split2048 members inside selected regions. Verify CSV+ROCTX+kernel/grid before attribution; compact split BIG may be guard-only but still counts. Same baseline pipeline/libraries/native weights provenance as native-gu-existing-att. Generator also emits optional per-family plans; run the combined plan once, not all five. No GPU executed here.

Exact useful dot FLOPs: compactGU2.02937204736TF; compactdown1.01468602368TF; nativeGU0.28991029248TF; nativedown0.14495514624TF. Uniform8192×6 routes/384experts=128queries/expert,336compact+48native. Formula2×experts×128×projections×K×M. All fragments valid for uniform BIG; excludes codec/quantization/activation/combine/shared FFN. This is NOT the actual128K route mixture26.89%native.

For each selected dispatch publish duration_ms, read_GB=GCEA_RDRAM_SIZE_REQ_sum×32/1e9, write_GB analogously, read_GB/s=read_GB/(ms/1000), write_GB/s, useful_TF/s=useful_TF/(ms/1000), and read-only roof fraction read_GB/s/245.314. Verify same SDK metric units before32conversion. GCEA requested traffic is not independently calibrated physical DDR traffic; read+write throughput cannot be compared as utilization of a read-only roof. Profile-pass durations differ from uninstrumented warm timings. Leave unavailable measured fields blank until root captures.

Prior actual compact Q2 control used different actual-roster Q distribution/allcompact weights, not this uniform mixture: corrected BIG+SMALL read10.084574560GB/write1.006318848GB in93.610163ms counter-pass (~107.73readGB/s,10.75writeGB/s), logical output1.006632960GB. Old scratch version16.844145824/3.819406848GB in102.903867ms. Warm uninstrumented down89.4927→84.2759ms; whole243.9804→237.9048ms. Do not divide corrected counter bytes by warm84ms and call it measured bandwidth. Store-only1.006GB/5.624ms does not isolate additive epilogue cost. Scratch elimination is already closed.

Current load_regs→WMMA→barrier→store_lds→barrier is K64-blocked. Activation loads may overlap current matrix; native weight/scale decode is in store_lds, and corrected compact Q2 scale-byte assembly waits occur before current WMMA. DDR→L3 interexpert prefetch could help only if measured exposed misses/waits and usable cache residency exist; it neither removes codec nor WMMA dependency/operand delivery cost. Other expert weights may evict current weights/activations, consume bandwidth and require additional lifetime/admission bookkeeping. No automatic savings from unique-weight bytes versus requested traffic; no global idle inferred. Root's actual fullprofile stage durations and this controlled bandwidth/work sample must remain separate.

Native ATT provider corrected independently: --att-library-path iq2-gu-att/provider (decoder), LD_LIBRARY_PATH includes BOTH ATT and counter-provider directories. Counter plan uses existing counter provider; ATT is a separate plan, not counter+ATT simultaneous.

## Corrected CURRENT library selection

Use `counter-plan-current-d39802f.json`, NOT the historical `counter-plan.json`: raster baseline predates the Q2 scratch correction. The new plan prepends frozen full128K run/runtime to LD_LIBRARY_PATH, preserving the exact existing executable, payloads and internal oracles. Offline ldd proves ALL four GGML libraries resolve there and SHA256 matches completed-run snapshot receipt (HIP28c701a5...). Public include diff294b710d..d39802f is empty; bulk header diff empty; changed files are mmb.cu, two attention implementations and a new additive private attention header. No existing public tensor/opparam ABI changed. This is an offline compatibility check, not a substitute for full internal GPU oracles on first execution. No current counters have been collected by this preparation.

NativeATT remains the older frozen baseline deliberately: native loader/rounding/geometry is unchanged, and its distinct provenance is retained. Do not call the old library's Q2 counters current. Current-library receipt includes exact resolved paths, hashes and executable hash. The core generator retains historical plan reproduction; current plan is an explicit separately recorded environment override, no rebuild.

## Current-library capture56302: PASS

Exactly four selected fifth-matching dispatches80/82/85/87 lie fully inside scenario0 packed8192 ROCTX. Each uses Y769 descriptor capacity (sentinels/other formats return); X CTA counts18/36/40/80 respectively. Do not count all769 as active experts. All three scenario oracles/replays are exact and process returned0. Raw counter/kernel/marker/agent CSVs and driver/completion retained.

|Stage|ms|Read GB|Write GB|Total GB|Read GB/s|Write GB/s|Total GB/s|Useful TF|Useful TF/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|compact_gu|114.3283|10.0894|0.2356|10.3250|88.2490|2.0608|90.3099|2.0294|17.7504|
|native_gu|29.9727|3.3455|0.0324|3.3779|111.6192|1.0802|112.6995|0.2899|9.6725|
|compact_down|63.0097|7.5373|0.8796|8.4168|119.6207|13.9592|133.5799|1.0147|16.1037|
|native_down|14.1555|0.4871|0.1250|0.6121|34.4125|8.8287|43.2412|0.1450|10.2402|

These are matched same-dispatch counter-pass bytes/time, not warm timing substitutions. SDK gfx1151 event77/78 and sum reduction verified; their descriptions are EMPTY. Byte conversion ×32 is empirically calibrated by the independent store-only output-volume control, not claimed as independently documented DDR units. Read-only roof fractions versus245.314GB/s are in JSON; total read+write rate is not read-roof utilization. No global saturation/idle conclusion follows.

Runtime libraries are pinned currentd39802f by offline ldd plus matching full-run snapshot hashes. This pass emitted no codeobject/runtime-maps capture: that is the identity evidence limit, not a claimed captured-text identity. Counter plan retains old executable, unchanged public/bulk ABI, all internal oracles. Native remains FP8/BF16 semantics; preferred/nativepolicy unchanged.
