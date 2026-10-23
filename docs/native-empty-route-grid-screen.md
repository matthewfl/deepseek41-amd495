# Native empty-route work avoidance screen

The model-free prototype preserves the original routed FP4 arithmetic and encoded weights, changing only row-tile scheduling: each route launches64/128 CTAs, and each CTA strides over its original8-row tiles. An independent prepare optimization writes all six gathered pointer entries before uniformly skipping FP8 activation work for compact slots. q1 retains the actual shared-activation launch and skips its producer only when no route is native. There is no new list/count scratch or workspace change.

Sources: tests/runtime/native_capped_prototype.cuh and screen_native_capped.cu. Build with hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 and current ggml/src/include paths. Environment DS41_CAP_TILES selects the cap; unset/zero uses the **original** routed kernels. DS41_CAP_SKIP enables the prepare skip. All work ran under shared flock, no model loading or production edits. The screen used official D5120/H2304/R6,30 independently owned experts, widths1–5, compact/approximately6%native/allnative, three rotated trials per case. Synthetic scratch is8MiB with expanded Q8 input at4MiB and native activation at5MiB, disjoint from the graph workspace even at30routes. The old18-route floor offsets would overlap for q5 and were not used.

All variants passed bit-for-bit full-output equality and exact payload checksums. Five initial45-case runs tested cap64/128, with/without skip, plus an uncapped loop-wrapper case. A corrected45-case skip-only run dispatched original native kernels, eliminating the loop wrapper as a confound. A final45-case component run timed the native stage alone over50 repeats. Native stage means producer, gate/up, hidden quantization, down, and output copy.

## Results

Representative full pipeline medians, milliseconds:

| Variant | Width/case | Original | Candidate |
|---|---|---:|---:|
| Cap64 | q3 mixed |1.12824 |1.40705 |
| Cap128 | q3 mixed |1.19459 |1.31899 |
| Cap64 | q3 allnative |2.17095 |2.51871 |
| Cap128 | q3 allnative |2.21239 |2.46739 |
| Clean skip-only | q3 compact |1.133329 |1.128937 |
| Clean skip-only | q3 mixed |1.236193 |1.240961 |
| Clean skip-only | q4 mixed |1.610777 |1.657553 |

Process/order variation remains; a few-percent difference is not promoted as a useful optimization. The capped loop raises gate/up registers58→66 and down149→176 VGPR, with zero LDS/private/spill allocation in either. Fewer active CTAs and increased register pressure explain concrete implementation risks; this is not an accidental LDS/spill regression. No production dispatch is proposed.

Native-stage medians with cap64+skip, milliseconds:

| q | Allcompact original | Allcompact candidate | Mixed original | Mixed candidate | Allnative original | Allnative candidate |
|---:|---:|---:|---:|---:|---:|---:|
|1|.028102|.018842|.028026|.018806|.764855|.928119|
|2|.048269|.021746|.139190|.249348|1.448254|1.662812|
|3|.063554|.023123|.149363|.252663|2.131279|2.351030|
|4|.075245|.023697|.294734|.377317|2.706561|3.012874|
|5|.084693|.024674|.304247|.379680|3.482531|3.778451|

The approximate6% mixture rotates selected IDs, so individual trials can have zero, one, or two native slots; q1's median mixed trial has none. Raw CSV includes the actual native-route count, and native-stage stderr has matching q/case/trial identifiers. Do not interpret each median as a fixed one-hot-expert measurement.

The allcompact native-stage cost is a measured conservative upper ceiling on savings from eliminating that entire stage: about2.54ms for40q3 layers,3.01ms for40q4 layers. Real traces include active native payload work. The cap saves only about1.62/2.06ms in those hypothetical allcompact rounds and loses when actual native computation is present. The traced~6.57ms native time therefore cannot all be attributed to empty CTAs. GPU compaction would need to preserve active parallelism and original register efficiency; the current results do not establish a material whole-model win from adding that complexity. Prepare skipping alone did not show a robust gain.

Raw CSVs/component log are docs/evidence/native-cap-*, native-skip-only.csv, native-stage.*. This is a support/reject screen, not a full production replay qualification. Because the candidates regress, no production kernel/workspace or replay-fixture changes were made.
