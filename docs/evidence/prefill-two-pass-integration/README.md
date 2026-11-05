# Qualified1024-row DS4 attention integration

Backend-only4-pass path: F32QforwardRoPE→F16pack,64×64/BK64QK,full-rowF32softmax/F16unnormalizedprobabilities withF32sink-awaredenominator,64×64/BK64PV+inverseRoPE. PVdimensiontilefast/queryouter preserves the measuredprobabilitycachelocality. No scorequantization; outputF32. Sharedstructuraleligibility/layout is in `ggml-ds41-prefill-two-pass.h`, used by both launch and `ggml_cuda_size_flash_attn_pool`. ExistingWMMA=0 kill switch remains effective. Allother attention shapes/widths takeexistingpaths.

Initialscope: gfx1151,1024queries,64heads,D512,contiguousF16K/V same tensor, non-nullF32sinks, exact512selectedcompressedcapacity/rawwindow128,masklesscausal, no paged/segmented/explicitposition inputs. Q accepts only two proven layouts: benchmarkheadmajor and productiontokenmajor permuted[D,H,T]→[D,T,H]. Qpack consumes actualfloat-elementstrides. The latter is essential: production intentionally avoids a full Q permutationcopy. CPUmetadata tests requirebotheligible and rejectmalformedstrides,maps,nullsink,distinctKV andwrongcapacity.

## Scratch lifetime and admission

ONE provider-owned251920384B allocation(240.25MiB) containsF32scores[1024,64,640] at0..160MiB;Qpack[64,1024,512]F16at160..224MiB;P[1024,64,640]F16atSAME160..240MiB;F32denominator240..240.25MiB. QK is the last Qreader. Same-streamkernel completion orders ALLQKCTAs before softmax writesP. PV readsP/denominator only; no capture/debugreader extendsQpastQK. This is kernel-boundary aliasing, not an in-kerneloverwrite orGGMLarena lifetime credit. Poolowner remains live through all four launches and captureexecution, pointersstable onreplay. No persistent/globaluntrackedallocation.

Coldpool105%/pagecharge264519680B for the singlebuffer. Conservative existingRoPE/index/visibility/aux allocationsbring actualoperator bound270618624B; observedpeak equals that bound. Both capturedQlayouts and changedpartialselections execute withinexactplannedbudget. Complete paired4115graph/cohortfinitefamily(6..1024rows,1..4members,oneallocationclass) remainsfloor11928326144B/kernelpool398565376B in BOTHfrozenbackend versions under `metadata-receipt.json` environment. Configured401408capacity×4 andbounded131072staginghistories retained. This is the owner-sizing TOOL receipt; production's earlierreported11676667904Bstartupfloor is different and this receipt does NOT assert they areidentical. A freshpairedserverstartup/admission is still required before claimingphysicalservingfit.

## Actual operator/numerical/replay evidence

PrivateONEfattnTU build24189 passed. ActualGGMLfixture final92607 returned0 under normalGDB: twoQlayouts×rawprior0/128, changedQ and selectionwidths0/1/7/16/31/127/511/512. Fulloutputreplay==uncapturedsameoperator andtokenmajor==headmajor EXACT. Specificbackendtwo-passcounter increments prove actualnewdispatch, notfallback. Eachcase has1capture/2replays/0fallbacks; warmup+capture+2replays requires4armedcalls. Allactualoutputs finite. Independent32coordinateFP64oracleNMSE2.46–2.78e-8,maxabs4.4e-6. Oracleincludescausalraw/compressedvisibility,forwardF32RoPE/F16Qboundary,sinksand inverseRoPE. It is sampled, notexhaustiveFP64. Parentmust additionallyqualify smallproductionstager features/journals/state andactualstartup; thisfixture is not modelquality/servingTPS proof.

Finalpairedactualoperator timing4140 usesCURRENTproductionHG2/W16environment in `timing-environment.json`, same frozenbaseline/candidate libraries, actualownedGGMLgraphcapture(replay9, fallback0). SevenpostwarmHIPeventmeasurements: baselinePAD8median21.565041ms vsnew16.842159ms =1.28042×. This includesexistingselection/visibility/coefficientwork. Full33554432-element baseline/new comparisonNMSE6.436e-8,maxabs7.94e-6. These nonzero differences followfullsoftmaxsummation vsoldonline topology, with unchangedF16probability/F32outputpolicy; no bitexactoldfusedclaim. Kernel-only synthetic1.49× does NOTrepresenttheactualoperator's measured1.28×. Initial unmatchedHG1timings31.56→16.71ms arepreserved butexcluded fromgainclaim.

## Fixture contract failures retained

Initialfixture improperlyrequested32MiBmetadataownerpool(max16MiB), thenomittedmandatoryLUCE_HIP_NO_AUTO_UMA/providerinitialization; corrected onlyfixture setup toexistingmaintainedcontracts. Providerassertlogretained. Anotherfixtureversiondisabledreplaybetweeneachreferencecall, thenusedonly3armedcalls (yieldedcapture1/replay1/fallback0); separatedreferencegenerationfromreplay andaddedfourthcall, preserving>=2replaygate. Failedlogs retained. No runtimeguard/providercontract wasrelaxed to pass tests. Earliestcapacityfailure'sfullstdout wasnotretained; exactmessagewas `invalid pinned owner pool capacity`.

Reproduce model-freefixture (holdsnonblocking sharedflock,oneprivateTUbuild):
```
python3 bench/run_check_prefill_two_pass_operator.py --run --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/prefill-two-pass-integration
```
`--reuse-backend` skipsrebuildingalreadyfrozenprivatecandidate. Actualproducer command/environment, compiledsourceshashes, fixturecommands, logs andpairedsummary committed here. No fullmodel load occurred inthisqualification.
