# Current195-VGPR kernel numerical diagnostic

Root explicitly authorized numerical execution despite the failed≤192two-CTA resource premise. Compile73877 and normalGDB66434 passed; complete device.text is byte-identical to the fixed195VGPR resource object. There was no resource variant or kernel scheduling change.

First actual64K source2 pair, raw129 plus exact noncontiguous selected memberships, union921: full65,536F32 outputs are finite. Against a full CPU unfused global-max/F16-P/F32-dot reference NMSE1.879e-8,maxabs1.478e-6; against **full** independentFP64 QK/softmax/PV NMSE2.078e-8,maxabs1.207e-6. Rows1/3, seven compressed selections, no compressed selections, random-input/logit stress and sink1000 all pass. Worst fullFP64 NMSE4.268e-8,maxabs1.641e-5; globalF16P maxabs2.321e-5. Sink-dominated output is exactlyzero. Payload frontier checks preserve actual source2 ratio2 causality; raw window shifts one row/query. Both32head CTAs read the same latentKV.

CPU input vectors are random finite F16, scores/accumulators/references fullF32 orFP64. Sinks vary byhead; onlineF16-P/F32-rescale is explicitly a numerical reorder, not bitidentity. Host broad-sanity assertion1e-4 is not a product quality threshold; exact metrics are retained for root review. This tests the kernel's raw F32 context before maintained output inverse-RoPE; packedQ is already at the F16 boundary. No full-model quality, RoPE composition, allocator admission, capture replay, performance or serving claim follows.

All7cases use at most~34.3MB deviceowners and at most2uniongroups, deliberately a numerical test—not a representative occupancy benchmark. No timing was collected. Shared lock released to FFN agent after normal termination.
