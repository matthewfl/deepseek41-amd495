# Complete-wave instruction work: compact GU, old native GU, Q_B

Offline existing captures only; no GPU/build, latency/stall totals or newgeometry. Classifier counts one stitched decoded instruction entry, including a v_dual asONE entry (not two arithmetic operations). WMMA first; s_wait*; barrier; VMEMload global/flat/buffer/s_buffer; LDSload/store; remainingv_* otherVALU; remainingSALU/control/other. VMEMstores separate. Instruction counts are neither issuecycles nor throughput/utilization. No clock/power normalization is asserted.

|Per issued WMMA|Compact IQ2 GU|Old native FP4 GU|Q_B BF16 GemmEx|
|---|---:|---:|---:|
|Complete observed waves|16|148|202|
|WMMA/wave|5120|2560|1280|
|TotalWMMA|81920|378880|258560|
|otherVALU|12.59063|36.34297|0.76328|
|VMEMload|0.56484|3.15352|0.25000|
|LDSload|1.00313|1.50313|1.00000|
|LDSstore|0.19375|1.13125|0.25000|
|SALU/control/other|3.86758|14.45156|0.86094|
|wait|1.74844|4.38203|0.37031|
|barrier|0.03457|0.06602|0.03125|

Nativecolumn is root's existing `native-packet-loader/complete-wave-instruction-mix.json`, copied verbatim, **before the newly qualified packetloader**. Do not interpret it as currentoptimizednative. Its classifier convention was supplied byparent and matches thisscript. Compact+QB are independently recounted from everycompletewave, not aggregateinstructionstats that might includepartialwaves. Compact has32880 decodeddualVALUentries; Q_B has0. Different WMMAoperand types(F16/BF16), geometry, outputboundaries, datasets and resourcepressure remain confounds, so this is an instruction-work comparison ratherthan a speedprediction.

## Coverage and arithmetic

Compact originalcapture `iq2-gu-att/ui_output_agent_62323_dispatch_7`:16/16waves begin attargetentryPC0x517000, end s_endpgm, allinstructionsCodeObj2 and PCwithinELFsymbol[0x517000,0x521ad0), num_insts==num_stitched, exactly5120WMMAeach. GUbigBM128/BN128/WTM32/WTN64: perwave TM2×TN4×twoGU×fourK16×80K64=5120. This is issuedmatrix work, not routetailuseful rows.

Q_B firstdispatchONLY `dense-qb-rocblas-att/ui_output_agent_37700_dispatch_1`:202/202waves begin attargetentry0x1df600, end s_endpgm, allCodeObj3 andPCinside targetfunction region, stitchcountsagree,1280WMMAeach. LibraryELFtarget st_size0, so regionend usesNEXTSTT_FUNCstart2023936(0x1ee200), not localbranchlabels. AllobservedPCs lie below1973808. Perwave16outputWMMAtiles×80K16=1280. The earlier driver had an unattributedcutoff warning across threecaptures; dispatch1's202waves independentlypasscompletecriteria. This does not certify laterdispatch155/348 nor whole-devicecoverage.

A WMMA16×16×16 counts8192FLOPs including multiply+add. CompactGUwave processes gateANDup; Q_Bwave is oneprojection. NativeGU'sdifferentBM/WTN halvesWMMA/wave, so raw perwaveinstructions cannot becompared withoutthis normalization. M/Ntail issued/useful differences are separately bounded by current128k-issued-ffn; they are not hiddenin this table.

## What this constrains

Compact otherVALU is16.5timesQ_B perWMMA, while LDSread instruction count is almostidentical~1/WMMA. This is concrete additionaldecode/scale/round/sign/addressinstructionwork, not missingmatrixarithmetic or presumed scalargridloads (those were alreadyproven64bit and stores128bit). Nativeoldpath is still~2.89timescompactotherVALU and5.58timesVMEMload perWMMA, consistentwithwhy its packetization removed realinstructionwork. Resource and dependencydifferences mean decoderworkcannotbeconvertedlinearlytoslowdown. IndependentVMEM/LDS/VALU/MATRIXexecutionmayoverlap; twelveVALUentries do not mean twelveuncoveredcycles or16.5×performanceroom.

Q_B alreadyuses substantialprefetch/operanddelivery and has residualvmcntwaits; its~25.8TF/s model-free result versus compactusefulrates cannot beexplainedsolelybyotherVALUcount. Prior GU codec-removal/earlylookup/losslessformat controls passedexactness, removeddependencies orVALU but failedwholeFFNbenefit. Thus another12.6→lowerinstructioncount proposal needs measurednetdelivery/resourceevidence, not thisratioalone. No newtile/format is proposed.

## Targeted next evidence

Do not collect anotheruniformmicrobenchmark. After the activefullserverprofile completes, use its actualselectedband/roster and functionidentity to determinewhether newlypacketizednative versuscompact changedshare/actualclock/physicalrequestpressure. If instructionbudget remains theuncertainty, one calibrated SQ instruction-level/issue-cycle pass on the SAME originalcompactGUkernel can corroborate dynamicWMMA/VALU/SALU counts and availableVALUissue/wait denominators; compareexistingknownQ_B measurements withscopekeptseparate. Needan installedgfx1151-supportedcounter withdocumenteddenominator, not assumedgfx12matrixbusy. ATTalreadyprovidesperwaveinstructionmix butcannotestablishglobalSIMDidleorpercentageofwallspentdecoding. No newGPUcapture isauthorizedbythisreceipt.

Recount commands:

```
python bench/count_complete_att_instructions.py ~/.cache/ds41-runs/iq2-gu-att/ui_output_agent_62323_dispatch_7 --expected-wmma 5120 --pc-end 0x521ad0 --output /tmp/compact.json
python bench/count_complete_att_instructions.py ~/.cache/ds41-runs/dense-qb-rocblas-att/ui_output_agent_37700_dispatch_1 --expected-wmma 1280 --pc-end 2023936 --output /tmp/qb.json
```

CodeJSONhashes andexplicitrejectioncountsare inreceipts. No walltime inferred fromsampledwaves.
