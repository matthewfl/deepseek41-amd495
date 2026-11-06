# Matched asynchronous GU ATT

Same qualified v2 binary/data as the numerical and negative timing receipt; selected third matching launch (N128), dispatch22 baseline /23 candidate. SDK7.14,64MiB ATT buffer,SE0/CU1/SIMD0. Both captured code-object `.text` hashes match the frozen binary. No truncated/dropped/unknown/error warnings were found in driver.log. Raw sizes and complete-wave counts are in receipt.json; all observed waves stitch fully and end normally. Baseline24 consumers and candidate24 consumers+12 producers each represent real work, not sentinel waves. Every consumer executes5120 WMMA instructions. This is selected-SIMD coverage, not proof of all device waves or achieved occupancy.

The candidate's four highest consumer waits (0x916b4,0x91720,0x9178c,0x918d0) contribute11,771,689 overlapping instruction-timeline stall units. ISA places these between direct global activation fragment loads and their use/reuse before WMMA; the last combines VMEM and LDS completion. The four producer vmcnt(4) sites contribute4,969,703 units and precede dependent weight-code/scale decoding.

Ready-publication vscnt0 at0x948e8 contributes780,233 units. Consumer retirement vmcnt/lgkm wait at0x91a0c contributes7,680; its vscnt wait contributes0; adjacent gl0 invalidate contributes99. Polling gl0 invalidate at0x912f8 contributes0 directly. Thus direct activation delivery is the largest observed immediate stall class. This does not establish that conservative invalidations are harmless: cache invalidation can affect later VMEM waits without stalling its own PC. A formally justified local-memory fence control would be a separate causal experiment, not a conclusion from these counters.

Wave timelines overlap; none of these sums are device-wall fractions. Baseline/candidate dispatch ordering and cached shared activation scope remain confounds for interpreting cache effects. The qualified warm timing remains negative (5.0126 versus6.7777ms), so no production integration is justified.

`reproduce.py` reads only saved decoded JSON/CSV and extracts `.text` using llvm-objcopy. Artifact root is recorded in receipt.json. It does not launch kernels or rebuild code.
