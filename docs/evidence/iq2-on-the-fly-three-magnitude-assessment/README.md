# On-the-fly three-magnitude IQ2 BF16 table: source-only closure

The completed four-stream128K profile is450.375TPS /1164.114s. Compact GU takes194.463s including BIG/SMALL; native FFN is separate. This assessment does not propose another implementation or claim that eliminating this component alone reaches1000TPS.

## Mechanism and exactness

The original [GU decode](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu) owns four weight rows per thread, gate and up, eight eight-weight packets perK64:64 BF16 rounds/thread/K64. Each packet obtains one eight-byte grid and signs from IQ2 lookup tables, computes the identical associated F32 scale, then rounds eight signed magnitudes. The canonical grid bytes are8/25/43; `byte>>4` maps exactly to0/1/2.

Computing `q4x_f2bf(d*8)`, `q4x_f2bf(d*25)`, `q4x_f2bf(d*43)` and selecting halves from two32-bit table words preserves the already-tested finite-scale/sign-symmetry domain, including signedzero, if d's F32 multiplication association remains unchanged. Rounding must precede packed sign XOR. The software RNE source is [qwen4exp-common.cuh](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/qwen4exp-common.cuh):37; changing to an unqualified BF16 instruction or reassociating d is not allowed by this argument.

A32-weight scale group is owned by four **strided** lanes: `(tid&7)={p,p+2,p+4,p+6}`. Its leader is `(lane&~7)|(lane&1)`, not a contiguous quad leader. Sharing the two table words requires two cross-lane broadcasts per packet; a source shuffle is not guaranteed to be a free register move. Leader-only evaluation introduces predication/control or another equivalent producer mapping. Inactive lanes do not imply proportionally fewer issued instructions.

## Instruction/live-state budget

|Per eight-weight packet|Original IQ2|Tested global BF16 table|Proposed on-the-fly table|
|---|---|---|---|
|Magnitude conversion/rounds|8signed scalar values|0|3rounds, or3in leader-only predicated code|
|Paired BF16 selection|none|4permutes plus selector construction|essentially the same4permutes/selector work|
|Sign application|scalar before round|packed XOR|same packed XOR|
|Table delivery|grid/sign lookup plus scale|two global BF16 table words|two cross-lane words plus scale/3magnitude formation|
|Reported static decoder population for8packets|704encodings|about456encodings|not compiled; same456-class consumer **plus** table formation/broadcast/control|

The456/704 counts are instruction populations for the audited decoder region, not runtime fractions or a measured dynamic saving. Scalar source bookkeeping adds three multiplies, three software RNE sequences and table packing before broadcast; machine fusion/scheduling is unknown. Computing independently in every lane changes64rounds to24perthread/K64. Sharing among four lanes gives6rounds/thread on an averaged-data-work basis, **not**6issued round instructions perwave: masked leader code still issues. It does not remove the failed consumer's selector work.

If all eight upcoming table pairs are prepared before current WMMA, the tables alone require16payload VGPR words, before grid/sign/raw lifetime. Original GU uses253logical VGPR; shortened live ranges might recover registers, but there is no source proof of a spill-free net reduction. Computing tables just before LDS stores avoids some persistence but puts formation/broadcast directly on the delivery dependency path.

## Why this is different, and why it is closed

The proposal avoids the global192B/256-weight representation, its849,346,560B hot48 owner and per-invocation pack, retaining original66B/256 IQ2 storage. That is a genuine memory/ownership difference from the failed table control. It does **not** produce a fundamentally cheaper selector consumer: it restores work to a consumer that already failed after removing all weight float conversion/multiply/rounding.

Relevant prior controls:

- [BF16-table source/ISA gate](../iq2-bf16table-source/README.md): zero decoder F32 conversion/multiply/round;64staticpermutes/16WMMA, versus original scalar rounds. This established the intended mechanism, not a gain.
- [AoSoA full qualification](../iq2-bf16table-aosoa-qualified/README.md): address/coalescing repair, same representation and exact outputs; not evidence that selectors are free.
- [Raw-packet lifetime control](../bf16table-raw-packets/README.md): delayed early table waits/copies, exact output; GU-only changes did not establish a whole-FFN gain. Frozen source is `/home/llm-server/.cache/ds41-runs/actual-iq2-bf16table-raw-packets-source/raw-packets.cu`, `nibble_magnitude_table`, `nibble_store8` nearlines2152–2168. Its codeobject and ISA gate receipts are linked in that evidence directory.
- The matched ATT analysis in [raw-packet trace evidence](../raw-packets-att/README.md), distinguishes local instruction waits from wall/device idle. No new PC timing is inferred here.

The prior raw-packet ISA gate already moved the AoSoA early waits atPC0x9c564/0x9c61c/0x9c6d4/0x9c78c: requests at0x9c528..0x9c740 precede first WMMA0x9c90c and drain at0x9cad8 after the matrix backedge. That mechanically successful delay did not establish a whole-FFN win; the new proposal cannot count those waits as an untouched opportunity. Exact ISA/source hashes are in [isa-gate.json](../bf16table-raw-packets/isa-gate.json).

**Conclusion:** no supported large instruction advantage over the already-tested table consumer. Avoid another format/selector implementation now. A future reconsideration would need evidence that the additional memory ownership/traffic, rather than selector/delivery work, dominates the qualified whole pipeline, and an emitted-ISA/register gate. No build, GPU test, production change or new memory-admission claim was made.
