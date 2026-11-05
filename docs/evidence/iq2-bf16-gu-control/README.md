# Exact IQ2 versus predecoded BF16 GU stage control

Source06a4bdc; session55195 terminal0, one privateMMBTU compile followedby gdb run under exclusive nonblocking sharedGPU/buildflock. No production dispatch/library/power changes. Existing production fusedGU128/128/32/64 templates, DS4 rounding/ascendingK accumulation; private WTYPE2 cooperative vector loader substitutes BF16 weight reads for IQ2 decoder. IQ2 remains253VGPR, BF16212VGPR; both55,296BLDS, private0/spills0, WGPmode1/wave32. These resource differences are inherent in codec removal, not separate geometry tuning.

Eight compact experts48..55, actualD5120/H2304 and exact maintained8192-row uniform/hot routing membership. Native and other experts are EXCLUDED SYMMETRICALLY from BOTH standalone stages; no duplicated fallback/work and no whole-pipeline/whole-model claim. Deterministic unique compact data, not real modelweights. Uniform selects1024routes,128/expert; hot2734routes,341–342/expert. Same BF16 activations and row maps in both.377,487,360B expanded GU versus48,660,480B compact GU, bothresident. Exact original arithmetic BF16 words are produced by existing mmb_decode_slice and checked independently against CPU dequantize_row_iq2_xxs+BF16rounding:188,743,680words match. Full GU output9,437,184B/25,196,544B finite and bitwise equal. This is not exhaustive allscale qualification or fullGGMLcapture/journal test.

|stage ms|uniform|hot|
|---|---:|---:|
|compact GU|2.856840|7.054480|
|predecoded BF16 GU, decode excluded|3.599920|9.101320|
|decode + BF16 GU|21.775440|26.410080|
|decode only|17.592199|17.429640|

Four alternating-order rounds, median-five events perstage, reported upper median of four roundmedians. No concurrent heavywork. All allocations/setup/oracle checks outside timing; decode+GU includes GPU expansion writes. Decode implementation deliberately reuses the existing exact slice function with eight threads/block;17ms is this simple control's cost, NOT a lowerbound on optimized expansion. Crucially BF16 GU is slower even with expansion entirely excluded:0.794x/0.775x compact/BF16. Thus this existing-loader control provides no basis for a hot-expert BF16cache or wider expansion implementation. Additional BF16traffic/lower effective throughput overwhelms any removed decoder cost for these matched shapes. This does not prove every possible BF16engine slower, but rejects this concrete algorithm/control; no tune/fullcompact15.85GB expansion follows.

Reproduce only in a coordinated freewindow: `python3 bench/run_iq2_bf16_gu_control.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output PRIVATE_OUTPUT --run`. Without --run only source/commands are prepared. Source, object and immutable copied paired-library hashes retained in hashes.json. NoGPUjob remains.
