# Actual four-stream16K FFN geometry and time

Read-only existing production trace, no GPU/build/new candidate. Frozen source7bab76d, `cohort2048-two-pass-marker-profile-v2`, calibrated query interval from its analysis.json;173.028s wall,378.759 aggregate freshTPS. These are four16K prompts, NOT a128K budget/proof. Exact aggregated grids in classes.json.

|Actual class|BM,BN,WTM,WTN/type|Calls|Kernel seconds|
|---|---|---:|---:|
|Compact BIG gate/up|128,128,32,64 /IQ2|185|24.9463|
|Compact BIG down|128,128,32,64 /Q2K|185|15.2520|
|Compact SMALL gate/up|64,64,16,32 /IQ2|185|6.0432|
|Compact SMALL down|128,64,32,32 /Q2K|185|4.0952|
|Native BIG gate/up|128,32,32 helper|185|6.7237|
|Native BIG down|projection2,128,32,32 helper|185|3.3499|
|Native SMALL gate/up|64,16,32 helper|185|0.0229|
|Native SMALL down|projection2,64,16,32 helper|185|0.0381|
|Native hidden BF16 transport|elementwise|185|0.5452|

Projection total60.4713s: compactBIG40.1983s(66.47%), compactSMALL10.1383s(16.77%), nativeBIG10.0736s(16.66%), nativeSMALL0.0610s(.10%). CompactGU30.9895s versus compactdown19.3472s; down is a substantial38.4% of compact projection cost, not an ignorable epilogue. Input preparation0.6680s and combine2.1960s are separate, not included projectiontotal. Family times are kernel sums, not independent whole-system speedup budgets.

## What grids establish, and what they do not

Most BIG calls(167/185) have reserved descriptorY768/769, from workspace `floor(routes*tokens/128)+experts+1`; SMALL Y769 in everycall is `2*experts+1`. Trace Grid_Size_X includes blockthreads: pairedBIG GU4608=18Mtiles*256, down10240=40Mtiles*256; SMALLGU9216=36*256. These are launch capacities, NOT counts of valid descriptors. `mmb_build_desc2` writes UINT32_MAX sentinels; kernels return on sentinel or mismatching format before MMA. Thus grid*tilemath would fabricate issued work and padding loss. Frozen default BIG threshold65: perexpert count>=65 selects ceil(count/128) BIG, otherwise ceil(count/64) SMALL.

The actual packed row count IS recoverable independently from native_hidden: its exact launch threads=`routes*inter` (inter2304 divisible256, no roundingambiguity). Histogram:141calls8192tokens;26calls8188tokens;18partialcalls512..7676tokens, exact values inJSON. Total token-layerrows1433952, routeinstances8603712. Useful expert projections=routeinstances*6*5120*2304=608.961099TF, excluding activation/router/sharedexpert/HC/transport math. Dividing by60.4713s gives10.07usefulTF/s, not a uniformfixture18TF/s or rawregister43TF/s. Effectiveexpertlayer count=1433952/65532prefillprefixrows≈21.88 pertoken at16K. Firstbands/causalcone amortization differs at128K; do NOT substitute this16K denominator for the separately derived128K wholemodel18.416GF/token budget, nor confuse expert-onlyprojection FLOPs with alloperators.

Final committed journal observation total8604637/native1101672(~12.80%) starts from0; it also includes other committed work beyond the packed-prefill route count(delta925), and retains no per-call/per-expert roster. It is not sufficient to partition exact usefulFLOPs by BIG/SMALL/format or derive issuedWMMA. NativeSMALL nearzero despite fullreservedgrid demonstrates why capacity-based arithmetic is wrong.

## Priority and missing evidence

Dominant observed loss is actual compactBIG GU+down40.2s, not nativeSMALL launchtails.167large calls account for38.2197s of compactBIG cost;18partial calls only1.9787s. This supports investigating actual compactBIG operand/issue delivery and skewedroute efficiency before spending more on tiny tails. It does not prove large padding: exactexpertcounts, descriptorlengths and selectedformat percall are MISSING. Uniform128routes/expert is not an adequate surrogate for these data.

Next bounded fixture should snapshot ONE actual packedFFN input/route roster and active PrefillLayerSnapshot lease under its current immutable epoch, before compute/retirement, then replay it in a model-free fixture with exactly those owned selectedweights/addresses and BF16input. Record perexpert counts + activeformat + validBIG/SMALL descriptorcounts; derive issuedMMA only from validdescriptors and actual tailmath, while retaining usefulcounts separately. Do not replace nativeowners with compact or forge activeversion metadata. Existing actual4x16K request, not another128K load, can supply it; source hook/test-only dump must be reviewed before implementation. If no retained exactweights/payloadowner exists offline, report that blocker rather than fabricate a realroster claim.

Even eliminating all60.5projectionseconds leaves112.6s versus65.5s needed for1000TPS on this16K workload; FFNalone cannot reach goal. A2xprojection improvement saves30.2s (~1.21x whole). Wider architectural work must also address dense/attention/other phases without changing activationprecision or canonicalcapacity.

Source checks: frozen `ggml-ds41-bulk.h` workspace/threshold, `mmb-ds41-bulk.cuh` launch grids and hidden transport, `mmb.cu` descriptor construction and sentinel/format guards. No runtime edits.
