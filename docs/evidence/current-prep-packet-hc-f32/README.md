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

## Same-binary dispatch proof and attribution

The single authorized SDK7.14 kernel/API/marker capture original95939/GDB605341 exited normally18.264s, pins unchanged and all20 exact-cache/HCquality/refund gates pass. Every kernel is assigned to the host packet by HIP correlation ID and enclosing ROCTX CPU launch scope, rather than GPU-duration containment. All20 expected packets close: every10ON packet has exactly two `ds4_hc_f32_partial` and two `ds4_hc_f32_finish`; every10OFF packet has zero. Graph dispatch counts are OFF[5,74,1,5]/ON[4,74,1,4] forsource8 and[5,24,1,5]/[4,24,1,4] forconsumer9. Thus the zero numerical difference is synthetic exact agreement, not silent backend fallback.

For non-census packets, source8 median HC pre-attention kernel sum6.476→3.112ms and HC pre-FFN6.999→3.458ms; consumer9 6.389→3.130ms and7.037→3.473ms. Across the two HC pre graphs, OFF norm+GEMM medians are approximately3.41+5.95ms(source8),3.42+5.88ms(consumer9); ON partial+finish2.480+.016ms and2.457+.016ms. Unchanged collapse/Sinkhorn/copy suffix work accounts for the remaining HC phase duration. Attention kernel medians remain approximately199.12/198.21ms source8 and64.13/64.07ms consumer9; HC post approximately1.62ms. These trace values establish dispatch/cost attribution, not fresh unprofiled performance ratios.

The demonstrated local HC cost reduction coexists with dominant source8 indexer/attention costs and does not substantiate a model TPS gain. API waits overlap GPU execution; observed kernel gaps are not global GPU idle. No subsequent source, precision, geometry, or profiling variants were run.
