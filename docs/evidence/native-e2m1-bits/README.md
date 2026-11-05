# Native magnitude bit-formula control: CPU proof/source preparation

Only mmb_load_native_fp4_tile magnitude lookup is replaced. Original levels0,.5,1,1.5,2,3,4,6 match exact F32bits: mag>=2 ((126+(mag>>1))<<23)|((mag&1)<<22); mag1=0x3f000000, mag0=0. Sign unary negation, original scale specialcases (255NaN,0subnormal), F32multiply and q4x_f2bf integer rounding remain unchanged. No exponent-folded multiplication shortcut or finite-only assumption.

Actual CPU4096cases (all16codes×256E8M0scales) passed exact F32/BF16 bits, including16NaN,12overflow and255negativezero outcomes. This proves scalar expression identity on CPU, NOT compiled HIP/GPU behavior. Generator prepares private TU+compile argument plan using current build command; no main edits/build/GPU. Next gate must show actual dependent levels global_load/waits absent, nativeGU/down BIG/SMALL resources/private/scratch measured, preserved specialcase math. Full actual operator hidden/final bitwise and matched wholeFFN measurements mandatory. No assumed material speedup or occupancy improvement; this is not another geometry/BF16expansion experiment.

## Compiled resource gate and actual ABBA: reject as material improvement

Compile62364 normal0 underflock-w300/timeout180, private link normal0, ABBA78478 normal0 underflock/90s. Four GDBprocesses baseline/candidate/candidate/baseline allnormal, fivealternating split/packed samples perprocess (first2discarded, median3), all3routing rosters and cachedreplay exact. Full503316480B outputdump EACHprocess has SHA73837d4ba19ba6084ffb732a1287e98a194d4af4c31f7dba3d8b56c719bd2c96. Canonical official native48 payloads/scales unchanged, deterministicdistinct compact336, syntheticinputs/routes/shared, E384/D5120/H2304/R6, packed8192 vs4independent2048. No authenticated actual selected-version/wholemodel claim.

NativeBIGGU remains152VGPR/36864LDS/private0/spills0; SMALL90/27648/0; downBIG102/27648/0 and SMALL70/18432/0. NativeBIG static32WMMA unchanged, scratch0. Integer bitfield/shift/add/cndmask replace magnitude-dependent global tableload; rawcode/scale completion waits remain. No occupancy improvement claimed. Actual decoded ISA also introduces controlflow for mag0/1 versus>=2; removing tableVMEM does not imply overall instruction/latency savings.

|Roster|Baseline processmedians ms|Candidate processmedians ms|Meanbaseline/candidate|
|---|---|---|---:|
|uniform|250.040,236.167|241.181,235.948|1.0190x|
|commonhot|322.256,354.215|331.182,340.780|1.0067x|
|disjoint96|245.960,259.180|256.183,267.859|0.9639x|

Broad timingwindows/drift; these are means of two processmedians, not extra independent samplecount. No consistent materialwholeFFN gain, reject integration/speedupclaim. Library/compile/link/sourcehashes and lddresolution retained. Current frozenbaseline hasQ2registerfix; no geometry/policy/precision/power changes. The report does not justify repeating minorformula variants. A separately profile-grounded packednative loader can address repeated code/scale VMEM rather than this nowclosed levels-only control.
