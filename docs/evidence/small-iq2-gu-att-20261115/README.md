# Current production SMALL IQ2 GU: complete-wave prefix evidence

Root ran the unchanged production-module fixture under GDB. Correctness passed
in 2.34 seconds and ATT collection/decoding exited normally in 30.73 seconds.
Full 12,144,384-word F32-store→BF16 agreement passed before and after profiling;
64 independent canonical decode/FP64 spots had NMSE1.183e-6/maxabs0.000512.
All poison, guards and immutable checks passed. This is synthetic independent
IQ2 data and reconstructed controlled routing, not a model-quality test.

## Capture integrity and scope

**The whole trace is incomplete.** The tool explicitly reports `Wave incomplete:
The trace was cutoff before all waves ended.` Raw size is66,850,784 bytes against
a67,108,864-byte buffer. Normal exit/oracle success does not override that failure.
No retry or sparse-grid substitution was performed. Only independently complete
function-entry→s_endpgm waves are analyzed; prefix/selection bias remains.

Kernel trace has exactly three matching launches: dispatch8,9,29922. ATT targets
third29922, full global grid9216×769, workgroup256, LDS27648, scratch0, SDK176VGPR.
The captured codeobject1 SHA18a6c7e1… equals the pinned extracted current MMB ELF
byte-for-byte. Compiler num_vgpr symbol114 and SDK176 are distinct receipts;
no occupancy is inferred from114. One CU1/SIMD0 was sampled. Raw ticks are not ns,
and sums of overlapping per-wave waits are not wall or global idle fractions.

514 waves decode:311 complete mathematical waves (166×1280WMMA,145×640WMMA;
305,280WMMA),195 complete zero-WMMA waves,8 incomplete excluded. Of the195,
34 are28-instruction format returns;161 execute43,633 or43,965 instructions,
including80 full K64 stages and1280 LDS fragment loads, but zero WMMA. These
waves are required weight cooperators, not safely removable dead work.

## Actual dependency chains

On complete mathematical waves, PC0x526e90 waits vmcnt0/lgkmcnt0 after next raw
flat_load_b64 packets and half scales; a v_mov_b16 packing write follows before
current matrix work. It has24,569hits/20.750M overlapping raw stall units.
PC0x5271e0 (5.625M) and0x5276a4 (2.778M) wait for dependent global sign/grid
lookups before decode/LDS publication. The grid itself already loads as b64;
there is no eight-byte-load packetization opportunity. Fragment waits at
0x527b20/b7c/bd8/c34 precede current WMMA and total13.931M raw stall units.
The complete mathematical waves execute31.900 other-VALU entries per WMMA.
These counts do not predict a gain from erasing waits. Prior BIG raw32-scale
wait removal measured only1.018x/0.993x, and the recently tested SMALL cached
selector gave only~3% complete-FFN gain. Neither is proposed again here.

## One different, bounded architecture gate

Current SMALL geometry is BM64/BN64/BK64, WTM16/WTN32, NT256. For q≤32, four
of eight waves have no active output-column fragments, but still unconditionally
load Ag/Au fragments before jact. Each such wave performs1280 LDS fragment loads.
A fixed BM64/BN32/BK64/WTM16/WTN32/NT128 specialization for q≤32 would remove
4×1280=5120 A-fragment LDS loads per CTA and halve duplicated wave/control and
barrier arrivals. Actual codec work is unchanged and must be redistributed;
skipping the four existing waves would corrupt half the weight tile.

The controlled4096 replay has154/223 SMALL IQ2 experts atq≤32 (1969routes).
The8192 replay still has104/159 such experts (1383routes). These are reconstructed
histogram marginals, not a census of the current live server. New per-thread
IQ2_ROWS would grow2→4 (roughly10 extra raw words), accumulators remain32words,
and LDS decreases27648→23040bytes. Compiler resources/actual residency and
redistributed decode latency must be tested. q33..64 retains the old kernel.
No2× or whole-server gain is predicted; this is a resource/numerical/complete-
operation gate justified by an observed inactive-wave delivery population.

Raw artifacts: state/qualification/prefill-fp4-20261115/small-iq2-att-projection/.
CPU reproduction: bench/ffn_small_att/analyze_capture.py.
