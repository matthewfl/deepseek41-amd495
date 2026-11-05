# Lossless F32-scale nibble layout: qualified, no runtime gain

This single profile-driven control replaces IQ2 grid/sign lookups with signed-byte register permutes and precomputed original F32 scales. It transforms only the actual48 experts with at least256 routed rows; all other BIG/SMALL work remains disjoint and unchanged. Original GU geometry, activation/hidden precision, K order and corrected Q2 down are identical in both arms. No production dispatch/configuration change.

Repaired GDB27055 exited normally. Every1,132,462,080 transformed BF16 weight word across48 actual experts matches canonical CPU IQ2 decoding, with every packed code and F32 scale bit independently checked. Full113,246,208 hidden BF16 words and41,943,040 final F32 words match bitwise. Independent4096 permutes, exhaustive synthetic grid/sign/subscale tests and the separate6,094,848-case finite-scale/sign arithmetic proof also pass. Weight provenance remains prepared-GGUF baseline weights plus actual captured input/routes, not authenticated captured live payloads. The host-oracle bug and unchanged device-text proof are retained in the source evidence directory.

|Median over four alternating windows|Original|Nibble layout|
|---|---:|---:|
|GU including classification/packing/fallback|150.860ms|152.521ms|
|Whole routed FFN|235.522ms|239.455ms|

Both distributions overlap; no material win. No further tuning or production integration of this variant. The operator results are not full-model HTTP throughput.

Every candidate invocation pays GPU descriptor construction and repacking:291,962,880B original reads plus707,788,800B packed writes, with original weights still allocated. Independently timed descriptor0.018648ms and pack5.704504ms are diagnostic components, NOT values subtracted from paired totals to infer another measured result. Steady device owners6,183,199,844B plus47,185,920B one-expert oracle owner are below the diagnostic13GiB cap; this is not production memory admission. Both arms hold the same allocations.

Generated code confirms247 versus253VGPR, unchanged55,296B LDS, zero private storage/spills/scratch, absent consumer global grid/sign loads and32 register permutes; static WMMA/operand LDS counts agree. Thus the intended mechanism was actually changed, but removing table dependencies did not deliver a material speedup. Scale multiplication, integer-to-F32 conversion and software BF16 rounding remain in the weight consumer. The earlier actual-GU instruction audit identifies substantial work in these populations; a separate source-only assessment now considers precomputing a three-value BF16 table per scale group to remove them, at increased bytes. That is a new representation hypothesis, not a result inferred from this failed speedup.

Raw commands/hashes/resource receipts, all48 expert checks and timing windows are retained alongside this document. No full model restart was needed; full four-stream128K HTTP baseline remains401.849TPS, and1000TPS remains unverified.
