# Current routed families: six same-dispatch request profiles

Original execution **32551 exited 0**; all six SDK/GDB children exited normally and the shared GPU lock was released. No new build, kernel, extra numerical process or model load. The exact already-qualified host, d42af260… backend and c382e331… MMB bank from [current GU](../current-hist-selector-gu-counters/README.md) are reused unchanged. Each process reruns the full split/packed/capture/replay/count/immutable checks before profiling. Expected native HIP/HSA mapped bytes and all frozen pins pass.

The historical arm reconstructs only retained global q/formats at band126976/layer0: four2048-row members,49152routes. Per-token membership and compact inputs/weights are synthetic; eight authentic native payloads are assigned to the historical native-format IDs. This is not the current full-run adaptive roster or an accuracy/model-speed benchmark. Balanced control preserves total/per-format routes, not equal BIG work. See the linked GU receipt for the deterministic six-unique-experts mapping and CPU census.

Exactly six GCEA-only captures: compact DOWN, native GU and native DOWN × two arms. Each JSON has one counter callback/two derived values; sums match CSV. Sole selected dispatch joins the exact same kernel and is contained in same-process `prefill_ffn scenario=0 mode=packed8192` ROCTX. Block256, gridY769; channel grids40/36/80 and LDS36864/36864/27648 respectively, scratch0. Fifth ordinal is verified through these joins, not assumed. No SQ group or additional capture followed.

## Per-kernel work denominator

| BIG role | Historical useful / issued16 rows | Balanced useful / issued16 rows | Historical / balanced issued WMMA |
|---|---:|---:|---:|
| Compact DOWN | 35,668 / 36,912 | 39,401 / 42,112 | 106,306,560 / 121,282,560 |
| Native GU | 9,751 / 9,808 | 9,751 / 9,856 | 56,494,080 / 56,770,560 |
| Native DOWN | 9,751 / 9,808 | 9,751 / 9,856 | 28,247,040 / 28,385,280 |

GU useful FLOPs=`4*5120*2304*q`; DOWN=`2*5120*2304*q`. Issued replaces q by16ceil(q/16), WMMA count divides by8192. Historical native padding is only0.585%, balanced1.077%. Launch capacity is not active-CTA count; sentinel/wrong-format returns are excluded from CPU work census.

## Same-dispatch results

| Arm / role | ms | Read GB | Write GB | Read / write GB/s | Useful / issued TF/s |
|---|---:|---:|---:|---:|---:|
| Historical compact DOWN | 57.899479 | 5.603959 | 0.729887 | 96.788 / 12.606 | 14.534 / 15.041 |
| Balanced compact DOWN | 70.978400 | 6.997233 | 0.805890 | 98.583 / 11.354 | 13.097 / 13.998 |
| Historical native GU | 33.185561 | 4.452173 | 0.046960 | 134.160 / 1.415 | 13.865 / 13.946 |
| Balanced native GU | 31.611040 | 4.611190 | 0.046737 | 145.873 / 1.479 | 14.555 / 14.712 |
| Historical native DOWN | 16.758480 | 0.639934 | 0.199228 | 38.186 / 11.888 | 13.728 / 13.808 |
| Balanced native DOWN | 17.133000 | 0.668802 | 0.198932 | 39.036 / 11.611 | 13.428 / 13.572 |

These are GCEA SIZE_REQ×32 calibrated request-domain bytes. They are **not independently proven physical DDR traffic**, global busy/idle or a hardware-utilization percentage. Rates use each counter dispatch's own timestamps. The six independent processes are not a simultaneous stage timing decomposition or a warm A/B performance benchmark; do not sum their times into a full-FFN latency.

## Main-tensor logical accounting

| Historical role | Encoded payload repeated per N descriptor GB | Repeated activation/hidden input GB | Output GB | GCEA read / first-two logical terms | GCEA write / output |
|---|---:|---:|---:|---:|---:|
| Compact DOWN | 1.362493 | 6.574326 | 0.730481 | 0.706 | 0.999 |
| Native GU | 1.002701 | 3.594609 | 0.044933 | 0.968 | 1.045 |
| Native DOWN | 0.501350 | 3.594609 | 0.199700 | 0.156 | 0.998 |

Encoded per-expert/N-descriptor payloads are3,870,720B compact DOWN,12,533,760B native GU and6,266,880B native DOWN. Input repeats across40/36/80 output-channel tiles respectively; main-input payload/route is184,320/368,640/368,640B. Output is20480/4608/20480B per useful route. These source representation-level terms omit metadata, literal lane duplication and tiny table lookup references; cache sharing can make them far larger than GCEA requests. Native DOWN's low read ratio does not mean it performs fewer logical hidden loads or proves a cache level/DDR rate.

Current DOWN writes are approximately the useful F32 output payload. The old pre-SSA3.8× Q2 write discrepancy is not present here; do not reopen the already-corrected private-array/store hypothesis. Padded matrix work is too small to explain a multi-fold deficit. Native GU has lower useful TF/s than current compact GU despite higher request GB/s, but neither quantity identifies a unique issue/delivery bottleneck or guarantees a vendor win.

## Integrated budget and next decision

The finalized current full trace reports compact GU151.214s, compact DOWN97.082s, native GU69.391s and native DOWN41.826s (359.514s summed matrix-family kernels). These include BIG and SMALL; the fixture profiles above are BIG only, use a separate historical histogram and different execution context. Full-run format-specific useful/issued work is still not recovered from capacity grids or final journal totals. No fixture TF/s is multiplied into these seconds to forecast server speed.

The current evidence supports the parent's bounded matched native-GU rocBLAS control as a discriminator of a different matrix schedule at unchanged BF16/F32 edges, rather than another compact codec/store/locality variant. That control must charge its own complete operation and qualify math; the13.865TF/s sample alone promises no gain. No further profile/build is proposed by this receipt.

Reproduce offline: `python3 bench/analyze_current_hist_ffn_remaining.py`. Preparation/runner source is `bench/prepare_current_hist_ffn_remaining.py` / `bench/run_current_hist_ffn_remaining.py`; execution requires separate authorization and shared lock. Raw selected counters, exact joins, pins and callback checks are retained here and in `~/.cache/ds41-runs/current-hist-ffn-remaining-v1`.
