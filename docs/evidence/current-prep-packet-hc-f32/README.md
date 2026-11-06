# Full PREP backend F32 HC fusion qualification: source/host gate

The private driver derives from corrected v4: source8 and consumer9,2048rows at129024,131072capacity,64512 seeded compressed rows, shared compressed-cache policy and exact source maps. Production graph.cpp is included unchanged, with SHA equal to frozen v4. There is no device build/runtime source edit.

The only test wrapper surrounds synchronous backend graph compute. It checks exact F32 HC RMS/matmul shape and names/default precision, counts two eligible HC pre graphs per packet, and temporarily marks their norm OUTPUT for OFF; saved flags are restored after compute, including exceptions. ON leaves them unmarked. Backend graph keys include flags; no manual full-PREP capture or scratch allocation bypass is used.

Reference source8 and restored ON comparison precede ABBA twice for both source8 and consumer9 (20 packets). All cache payload, selection carrier, generation/counters, source frontier and global journal remain byte-exact. Collapsed/residual/split/canonical F32 outputs and pinned HC coefficients instead use explicitly declared reassociation thresholds NMSE≤1e-7 and maxabs≤1e-3×max(1,reference maximum), with finite checks and unchanged poison/readback guards. This is a new cross-arm HC arithmetic comparison; no cache/selection tolerance is introduced. Restore/readback/quality checks remain outside packet timing; reference census includes printing and is not an uninstrumented timing.

Frozen artifact: `~/.cache/ds41-runs/current-prep-packet-hc-f32-v1`. Host build original8840 exited0,25.348s compile/.033s link. Source/runtime pins agree. Environment matches v4 except private runtime path and fixed `LUCE_DS41_HC_F32_RMS_DOT=1`; no F16Q or CACHE_B override. Candidate DSO is the previously qualified immutable integration build. Fixture weights and populated cache are synthetic; the smaller component control separately used actual HC checkpoint weights.

No GPU run yet. Proposed next gate is one bounded shared-lock/GDB600 numerical+ABBA session, followed only after PASS by one same-binary SDK kernel/API trace to prove two partial-kernel hits per ON packet and none OFF. The16GiB sizing receipt, all owner/refund contracts, no-FFN checks and production dispatch metadata remain inherited from v4.

## Untraced qualification

Authorized original13525/GDB inferior605181 exited normally in17.184s, pins unchanged, all owners refunded. All20packets executed exactly two eligible HC graph matches. Entire cache payload/carrier/generation/counters/global journals remained byte-exact, and all HC output/coefficient comparisons happened to be exact as well (NMSE0/maxabs0) for this deliberately synthetic fixture. Numerical tolerance was not expanded and no cache comparison relaxed.

Reference census printing is excluded from the eight ABBA timing samples per layer. Source8 medians OFF194.6275ms/ON193.051ms give1.00817×, but rounds0.97645/1.04580 expose drift and do not establish a material source-packet gain. Consumer9 OFF78.2015ms/ON71.417ms gives1.09500×, with rounds1.09470/1.09121. Restores, poison, readback and state comparisons are outside each packet timer. These are short synthetic full-PREP packet measurements, not model TPS or a production-serving claim.

An identical-binary SDK kernel/API/marker trace runner is prepared to establish actual two partial-kernel dispatches per ON packet and zero OFF. No trace has run at this receipt stage; graph match counts alone do not prove backend kernel execution.
