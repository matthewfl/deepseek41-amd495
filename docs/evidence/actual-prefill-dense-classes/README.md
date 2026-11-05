# Actual dense GEMM and remaining GPU work

Read-only actual four16K/cohort2048 markerprofile-v2, frozen7bab76d, same calibrated query interval as authoritative analysis.json. No GPU/build/runtime edits. Kernel CSV must be sorted by Start_Timestamp before associating operator packets: buffered CSV file order is NOT execution order.

## Dense role table

M outputchannels, N querycolumns, K reduction. Except HC, weights are MXFP8 decoded to BF16, F32activations roundedBF16, F32GEMM accumulation, BF16result promotedF32. Source-role assignment uses observed conversion sizes,128×128 rocBLAS grid, exact256thread/eight-value conversion rounding, and producer/consumer source; not SDK argument capture. Only unique dimension solutions are retained in classes.json; ambiguous packets remain unresolved.

|Role|M,K|Actual N family|Calls|GPU s|
|---|---|---|---:|---:|
|Attention outputA,8distinctgroups|1024,4096|2048,2047,partial|5920|7.3914|
|Attention outputB|5120,8192|2048,2047,partial|740|7.0267|
|Expanded Q_B|32768,1280|2048,2047,partial|740|5.9461|
|Sharedexpert gate+up|2304,5120|8192,8188,partial|370|3.6176|
|Sharedexpert down|5120,2304|8192,8188,partial|185|1.6869|
|Engram WKV|25600,6144|2048,2047|64|2.4312|
|Lowrank Q_A|1280,5120|2048,2047,partial|740|1.0167|
|Indexer inputprojection|512,5120|2048,2047,partial|764|0.4938|
|HC mix, genuine F32|24,20480|member2048/tails|1504|4.8140|
|Unresolved otherdense|notuniquelyidentified|includes mixed/F32other|1356|1.4785|

Sum35.9029s. Full2048 dominant examples: outputA4512calls6.0206s; outputB564calls5.6422s; Q_B564calls4.8010s. Tail2047 adds832/1.0933s,104/1.0385s,104/.8972s respectively. Packedfull8192 sharedGU282calls2.9189s/down141calls1.3598s; source already combinesfourmembers here. Engramfull2048 56calls2.1274s.

HC association is especially strong:1504 scalarF32GEMMs are immediately followed by HC_pre_split,4.813999s; only16other same-symbol calls total0.000219s. Source hc_fn tensors are F32[20480,24]; RMS_NORM materializes F32normalized input before GEMM. Existing F16-only fusednormmix changes normalization/contraction order and is NOT valid drop-in under current precision/numeric policy. FFNagent independently audits this path.

## Other29.7seconds are not one unknown compute kernel

Authoritative name-family sums: conversion9.8160s/33570calls; HC5.3657s/6232; normalization3.7245s/5173; copy/fill3.6661s/215567; expertprep/combine3.7036s/740; indexer1.3338s/488; selection.8697s/954; RoPE.5594s/2808; unclassified.6872s/9446. Some groups are FFNadjacent and must not be relabeled allnonFFN. Counts are not lostwalltime: copykernels total3.666s despite215k launches; parent phaseanalysis places most preparehostminusGPU in waits/dispatch, not allocator0.07s.

## Architectural implications

OutputA+B14.418s is the largest densepair. OutputA's8groups have different weights and disjointheadcontexts; replacing8calls with stridedbatch changes dispatch/tiling but does NOT remove FLOPs. Already-qualified2048→8192 libraryscreens showed about1.00xQ_B/1.06xoutputB; no evidence supports2x from simply widening crossstreamcolumns. Q_A→RMS→Q_B cannot legally collapse to one linear matrix. Sharedexpert is already packed8192, not fourserial2048 GEMMs. Re-decoding weights eachoperator costs only2.7115s total; cachealllayerweights is neither a40swin nor automatically admitted.

Concrete coherent next transport path, if undertaken alongside a largerFFN win: retain Q_B's CURRENT BF16result as typed input to Qpack, expandF32inregisters, sameF32RoPE andsameF16rounding; avoid BF16→F32fullQpromotion. Separately have PV complete SAMEF32accum/division/inverseRoPE then exactexistingBF16rounding into outputA'sgroup-majorRHS layout, eliminating F32groupmaterialization/packing/conversion. Do NOTchange GEMM epilogue toF16 or eliminate existingBF16rounding. Qualify dtype/layout/singleconsumer/strides/masks/lease/arena ownership and bitwiseproducer-consumer tests before timings/admission. This reuses existingphaseMAX only with a freshownerproof; no genericmemorycredit.

Observed directtargets: Q_Bpromotion1.148s, Qpack1.691s, outputA inputconversion2.756s, plus unassignedpacking. Even removingall9.816conversion+1.691Qpack+3.666copy (impossible) saves15.17s/173.03s (<1.10x); this is materialtraffic cleanup, NOT the1000TPSbreakthrough. A2xdenseengine acrossall35.9s would save17.95s (~1.12xwhole), and existinglibrarytests do not establish it. ActualcompactBIG40.2s remains larger optimizationpriority; typedtransport should not become a broad rewrite that displaces it.

Source: graph.cpp2477–2594 attention projections/grouping;5153sharedexpert;8260HCpre; deepseek4_engram_apply.cpp85WKV; convert.cu828–875 eightvalues/thread; ggml-cuda.cu existingMXFP8conversion/BF16BLAS/F32promotion. Retained earlier producer-consumer-materialization-audit.md has exacttransport byteexample and limits. Table carefully separates uniquelyinferred roles from unresolved1.479s; no fabricated BLASarguments or precisionchange.
