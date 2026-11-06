# First-boundary routing/activation amplification

Follow-up to [HC causal diagnosis](../hc-f32-stager-causal/README.md). This is a diagnostic, not a performance or full qualification run. Host-only compile65460 returned0; paired GDB39176 completed OFF6.027s/ON4.225s, both returned1 at their unchanged known gates. Immutable pins passed. Same older3408-derived HC bank9d811… in BOTH arms; not current selector MMB. No device code/math/threshold changed. Raw artifact `/home/llm-server/.cache/ds41-runs/hc-f32-stager-routing-v1`.

The private test exports at the existing finish synchronization, before failing the residual check. Capture src2/3/4/5 supply routing IDs/weights/journal/formats; original bulk producer src5 supplies graph-owned scratch. `ggml_ds41_bulk_layout` supplies offsets. Bulk input is BF16, not Q8: `ds41_bulk_input` rounds F32 to BF16, then native activation additionally applies existing block32 FP8 rounding and restores BF16. The existing normalization feeding this bulk input remains unchanged.

For first member2048tokens ×6routes:

- All12288 routing IDs and expert sets are identical. Formats, bounds, BIG/SMALL descriptors match byte-for-byte. Compaction source/destination arrays differ in ordering, but every expert's complete `(source,destination)` pair set is identical. This excludes changed expert selection or wrong row mapping in this observed boundary.
- Routing weights differ only slightly: NMSE6.1813e-12,maxabs5.6028e-6.
- Compact BF16 activation1059/10485760words differ (0.0100994%), spread across701tokens. Maxabs0.015625; for values whose magnitudes are both at least0.001, maximum distance is1 BF16 ULP.
- Native FP8-rounded BF16 activation63words differ (0.00061035%), across62tokens. Maxabs0.125; maximum16 BF16 ULP for magnitudes>=0.001, consistent with coarser FP8 rounding.
- Across ALL values, ordered BF16 ULP distance can be large near zero/sign crossings (26729 compact;128 native), so this is not a uniform one-ULP claim. Physical maximum differences and normalized errors are included in JSON.
- Expert-aligned hidden BF16: compact NMSE3.5534e-8,maxabs0.015625; native NMSE6.3078e-8,maxabs0.00012207. Both use original route-slot ownership; comparison aligns by expert identity.

**99.99999325% of observed routed-FFN output squared error lies on tokens whose compact BF16 activation changed.** Tokens with neither compact nor native input-word changes contribute only6.75e-8 of error energy. Native-input-changed tokens account for11.56% (overlapping subset, not an additive partition). Thus the observed large amplification is localized to activation rounding differences, not expert/row mapping. This is observational localization, not a counterfactual decomposition of each format's contribution; route weights also change slightly.

The original strict residual failure remains. The preceding diagnostic showed fused HC mix closer to independent FP64. These facts support evaluating ordinary F32 reassociation through a separately declared inference-quality screen rather than treating the synthetic residual threshold as proof of bad model quality. They do not establish model quality, cancellation/restart qualification, or permission for default enablement. No further microprobe is indicated by this evidence.

`bench/prepare_hc_f32_stager_routing.py` reproduces source preparation; `bench/analyze_hc_f32_stager_routing.py ARTIFACT` reproduces CPU analysis. Raw snapshots remain outside git. JSON includes hashes, full source-observation diff, unchanged pin gates and full failure logs are retained here.
