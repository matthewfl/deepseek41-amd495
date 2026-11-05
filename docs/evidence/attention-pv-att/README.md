# Existing PV operand-dependency trace

Session27363 terminal0, no build/kernel change, timeout120 under exclusive flock-w60. Existing attention-dense-overlap/control,2048queries/H64/D512, raw128+selected512 lateband129024/compressionratio2 (65536compressed backing). First pv_tiled only, CU1/SIMD0,32MiBbuffer, no selected-region filtering. Full output/scores bitexact and independent attention/dense FP64 checks passed. Instrumented timings are not sustained performance claims; current executable also contains an earlier QK staging control, so its QK timing is not the production baseline. The selected PV function is unchanged.

Integrity: raw ATT13,651,968B (below33,554,432B capacity); no dropped/truncated/unknown/incomplete warning in driver.817decoded wave files, allCU1; everywave has160WMMA (four accumulators×fourK16steps×tenK64stages), num_insts==num_stitched each. Aggregate130720WMMAhits equals817×160; all entry/exit hits817. This validates the observed population, not all-device trace coverage or globalidle. TargetSIMD0 explicitly; occupancy/other-SIMD data are not converted into whole-device wall fractions.

PV actual function9836bytes SHA256 `8b4309b1f239e4d5780576c2a9a8953fcc9089413bf53c7fb1245805d60776cb`, extracted from codeobject2 symbol `_ZN20ds4_prefill_two_pass8pv_tiledEPfPK6__halfPKfS3_PKiS7_S7_iS5_b`. Bytes exactly equal frozen attention-dense-overlap/kernels.hsaco and previousQKATT codeobject. Resources104VGPR/18432LDS/scratch0/128threads; actual grid8dimensionCTAs×2048queries (SDK global grid256×8192). No occupancy claim from counts alone.

|PC|Instruction dependency|Hits|Observedwave stall|Stall/hit|
|---|---|---:|---:|---:|
|0xd0c0 vmcnt0|KVglobal128b→eight16btranspose LDSstores|32680|23510771|719.4|
|0xd11c vmcnt0|probabilityglobal128b→LDS128bstore|32680|18284015|559.5|
|0xd17c vmcnt0|selectedglobalID32b→bounds/address→KVglobal128b|32680|15302702|468.3|

Each32680=817waves×40packetloopiterations (fourpackets/thread×tenK64stages). These waits are BEFORE the WMMA block; LDSwait entries are substantially smaller in this observed population. This supports a serial staging/operand dependency hypothesis, not a quantified2× opportunity or DDR saturation conclusion. Earlier GCEA PV1273.6MBread/267.7MBwrite is a separate counterpass and must not be divided by ATTduration.

## Architectural direction supported by this capture

First candidate to design is a real K64 packet-stage pipeline: resolve upcoming selected rows and issue probability/KV vector loads while current LDS bank is consumed, then transpose/store after current WMMA. Current source does synchronousglobal→LDS→barrier→WMMA→barrier for eachstage. TwoLDSbanks raise18432→36864B before extras, potentially reducing CTA residency; fouruint4 weight and fouruint4KV packets/thread add32logicaloperandwords if held together. Pre-resolvedfourrowIDs and CFG/SROA handling must be budgeted. Register/LDS/ISA gates and complete numerical checks are mandatory; no implementation is included/approved by this receipt. Removing waits in ISA is insufficient—earlier GUcontrols removed waits without netgain. Benchmark wholeattention, including any preparatory work.

This differs from the alreadyrejected fused16keyonline schedule, which repeatedly performs cross-wave reductions/softmax/rescaling. A full perquery gatheredKV owner would be1342.18MB F16 (plus optionaltranspose), with extra writes/reads/admissionpressure; do not promise itsbenefit from lookupstalls. A cheap IDstage can remove some dependentaddress work but is not byitself a credible2× fullattention claim. Fullattention148.3s/1350s means even2× attention remainsonly~411TPS; wider1000strategy mustaddressotherstages too.

Raw wave/codeobjects remain ~/.cache/ds41-runs/attention-pv-att. No further capture/tuning was run.
