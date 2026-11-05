# NT640 paired ATT: producer delivery works, no performance win

Session49441 exited normally and decoded both first matching dispatches5/6, CU1/SIMD0/SE0. The captured complete `.text` is identical to the numerical/timing-qualified codeobject. Baseline has28 complete5120-WMMA waves; NT640 has13 zero-WMMA producers plus52 complete2560-WMMA consumers. All observed waves stitch completely, execute161 barriers and end normally. Zero-WMMA producers are useful work, not sentinels. Sampled work populations differ; do not compare raw aggregate stalls as matched wall time.

| Selected-wave role | Median stage outside barrier | Median barrier latency | Max observed concurrent role waves |
|---|---:|---:|---:|
| Baseline consumer |6376.5|294.5|4|
| NT640 producer |4914.5|51|1|
| NT640 consumer |2833|2205|8|

Units are decoded instruction-timeline units. Baseline stages are K64 half-phases rather than equal BK32 producer stages. NT640 observed max total concurrency is9. Wave intervals do not identify CTA membership or whole-device occupancy. Producer completion remains slower than consumer work, with consumers waiting at the common barrier. Relative to earlier NT384 traces the producer is faster, but separate captures and changed residency do not isolate a causal speedup.

## Remaining dependencies

* **Activation delivery:** `0x95714..0x9572c` issue all four B packets, then `0x95734 vmcnt(3)` waits for the first return:611.4 stall/hit. `0x95768 vmcnt(0)` final wait is133.4/hit. This is one batched request burst, not the former four serial ID/load/consume chains. IDs are hoisted and u32 addresses compiled as intended. Load parallelism is present; the first activation return still delays the producer.
* **Raw IQ2/scale:** all sixteen raw requests issue before `0x942e0 vmcnt(15)` (334.4/hit); scale return `0x942f4 vmcnt(13)` is162.0/hit. No per-row scale merge drain has returned.
* **Grid/sign:** `0x9449c vmcnt(0)` precedes grid-byte conversions and is96.9/hit. Dependent raw-packet→index→grid/sign requests still exist; the first lookup instructions follow `0x94350`. They are not the dominant observed producer wait PC. These waits establish dependency, not an opportunity of their summed duration.
* **Consumers:** `0x93f08 lgkmcnt(1)` drains B-fragment delivery before A loads; `0x94008 lgkmcnt(0)` drains fragments before WMMA. They account for112.4/113.8 stall/hit. WMMA PCs have roughly35–38 stall/hit. No hardware bank-conflict or whole-device issue-utilization inference follows solely from these values.

Producer decoded work is113,442 other-VALU entries/wave (about709/BK32 stage); it remains substantial canonical decode/address/BF16 work. NT640 consumers execute3840 LDS-load entries/wave: sixteen consumer waves yield61,440 per logical CTA versus40,960 for eight original consumers, a1.5× fragment-load entry increase (B is duplicated, A unchanged). Total decoded entries per logical CTA, reconstructed from complete role counts, are1,003,408 versus847,288 baseline, about18.4% more. These are ISA event counts, **not** instruction-time or wall fractions.

The gate proves the intended complete producer pipeline is scratch-free, and the trace proves overlap between producer/consumer roles. It does not establish a producer VALU issue floor: activation/raw return waits remain material and selected-wave issue competes with more consumers. Neither adding producers nor removing grid waits has a supported2× gain claim. The authoritative unprofiled result remains5.018→6.521ms (29.9% slower), cached-activation/raw-GU scope. No integration or further variant is justified from this capture alone.
