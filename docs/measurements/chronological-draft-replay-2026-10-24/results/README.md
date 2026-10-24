# Completed chronological native/marked-Q8 screen

**Native serving-cache reproduction is exact; marked dense Q8 is rejected for the cold goal.** Root executed all eight bounded jobs successfully using source5a793f1, artifacts at `~/.cache/ds41-runs/mtp-chronological-native-q8-marked-v1`. This independent CPU audit read the completed files; no new GPU/model execution or source behavior changes.

Coverage is complete: native and Q8 each contain52cold+26continued states, three complete chronological passes (156+78executions/artifact), identical validated position order and expected per-step append counts. Each head replay contains52/26unique original source IDs; every51/25uncensored target-labelled state is included. Final rounds remain censored. No missing-state selection bias is hidden by the comparator.

All78 native `hidden.f32` **and** `confidence_hidden.f32` outputs are byte-identical to original captured files, including previously mismatching cold042. Every pass reports zero captured-hidden relativeL2 and exact whole-phase hidden/confidence repeats. Native1K chains match all76uncensored original chains. The previous independent/full-context replay's~.274hidden error and77/78chain reproduction were a replay-geometry mismatch, not evidence of a production model defect.

Steady incremental core timing (all three passes, first state excluded separately):

|Artifact|Cold153samples mean ms|Continued75samples mean ms|
|---|---:|---:|
|Native|6.84458|6.74573|
|Marked dense Q8|7.17166|7.11897|

Q8 is slower by.32708/.37324ms. Head means excluding first case: native2.15785/2.13132ms, Q82.18787/2.11809ms. These are standalone component timings under sequential artifact/phase execution, not online TPS predictions or a confidence interval.

**Initialization is not steady decode.** Native cold128-row initializer times were138.59/17.63/18.81ms across passes; continued138.23/19.57/18.23ms. Q8 cold114.45/17.61/17.48ms, continued113.11/19.39/19.42ms. First-pass setup differs greatly from later graph-warm initialization, and model loading is separately recorded in manifests. Earlier~13ms independent per-case MTP costs must not be treated as current B2 serving core cost; here steady core is~6.8ms and core+1Khead~9ms. Old full-window-reset quantization savings cannot be extrapolated to this path.

Conditional proposal results against **unchanged original target labels**:

|Phase|Native accepted proposals|Q8 accepted bounds|Native first-target hits|Q8 hits|
|---|---:|---:|---:|---:|
|Cold51states|75|72exact|43|41|
|Continued25states|36|37–38|20|21|

Cold015 loses a correct first proposal, cold040 loses two accepted proposals, and cold035 changes one incorrect second proposal to another incorrect token. Continued004 corrects the first proposal, but its second target row under the new prefix is unavailable, so that contribution remains bounded. Q8 matches48/51cold and24/25continued complete recorded chains. Cold output yield falls126→123(−2.38%) while core cost rises, so no full-Q8 qualification is justified. The continued gain is conditional and cannot rescue the cold goal. Strict target verification remains unchanged; these proposal differences make no final-target quality claim.

The actual Q8 loader reports25 `fp8_activation_origins`; native reports0. Effective recorded numerics are reference_linear1/reference_qat0/input_rms0 with context cache enabled. The corrected marked artifact is `~/.cache/ds41-runs/mtp-dense-q8-marked-v1/model.gguf`; earlier unmarked-Q8 screens are confounded and superseded for this comparison.

`independent-audit.json` stores exact coverage/timings. Original comparator reports are retained. `provenance.json` reconstructs the eight completed-job arguments from manifests and records post-run binary/output hashes, explicitly distinguished from launch-time hashes/shell audit. Original source IDs remain the primary join key, generated hidden paths are separate, and no replay output replaces target labels.
