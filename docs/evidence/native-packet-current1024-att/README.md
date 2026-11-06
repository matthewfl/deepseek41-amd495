# Current native GU: postpacket ATT

The current guarded packet loader still serializes packet/scale availability and dependent FP4 level-table loads before weight decoding can finish. This is a concrete overlap target, **not evidence that sampled waits dominate whole-device walltime**. No kernel variant was run here.

## Identity and correctness

Artifact: `~/.cache/ds41-runs/native-packet-current1024-att`. Reproduce offline analysis with `python3 bench/analyze_native_packet_current_att.py`. The execution driver is `bench/run_native_packet_current_att.py`; preparation/source plan is commit ee6ea7be. Compile, knob-OFF GDB, knob-ON GDB, and ATT all exited normally (completion receipt). Both fixture modes retain full split/packed and replay oracles across three scenarios. Scenario0 has exactly1024 unique routes to native expert0, using its original six payloads; other experts remain compact. Activations/routes are diagnostic, not captured authenticated versions.

Dispatch83 is matching BIG ordinal5, first packed correctness compute. Exact symbol is `ds41_bulk_native_gate_up<128,32,32>`: fixed BM64, BN128, WTM32/WTN32,256threads. There are36 M tiles and769 descriptor-capacity slots, but only288 real native CTAs (8 N tiles×36). Profile duration3.530ms is not an unprofiled performance result.

Captured codeobject2 declares164VGPR,64SGPR,36,864B LDS, private0/spills0. SDK's224VGPR field is separately reported and must not replace codeobject allocation. The **entire captured .text** matches bytes embedded in the frozen ring-run HIP DSO; hashes and offset are in analysis.json. This is the postpacket body, not the old152VGPR capture.

All4220 observed waves terminate and stitch correctly. Exclude4194 sentinel waves:26 real waves each execute2560 WMMA, total66,560. Peak overlapping *sampled real waves* is6; this neither measures device occupancy nor proves CTA residency.

## Executed work and waits

Complete-wave decoded entry counts per WMMA: other VALU12.8684, SALU/control6.8621, VMEM loads1.5902, LDS loads1.5031, LDS stores0.2563, waits2.7250. Dual operations count as one decoded entry. These are instruction counts, not cycles or wall fractions. Native geometry issues8 WMMA/K16,32/K64,80 K64 stages.

| PC | Steady hits | Decoder stall/hit | Source/ISA dependency |
|---|---:|---:|---|
|0x525bf4|4108|450.32|gate raw4B packet + E8M0 byte loads, wait before nibble extraction|
|0x5261e4|4108|444.77|same up packet dependency|
|0x52627c|4108|275.71|dependent global F32 levels-table return before sign handling|
|0x525c8c|4108|259.03|gate counterpart dependent level-table return|
|0x525494|2080|216.12|LDS operand b128 returns before gate/up WMMA|

4108=26×79×2 row groups;2080=26×80 matrix stages. The two packet waits are mixed vmcnt/lgkmcnt instructions: their decoder totals do not isolate a single memory domain. See pc-neighborhoods.txt and full-wave top-site receipt. Additional vmcnt0 at0x525934/0x525f24 follows a global_u16/readfirstlane sequence associated with guarded helper control; its precise ABI provenance remains unconfirmed, so it is not labeled weight traffic.

Source: [guarded packet loader](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu:130), especially packet/scale fetch, eight `levels` selections, scale multiply and canonical BF16 rounding. [Native wrapper](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb-ds41-bulk.cuh:81) fixes BM64. The native helper runs weight fetch/decode in the LDS publication phase; it lacks the compact path's raw-weight register-prefetch stage.

## Decision

A bounded next discriminator would preserve BM64/BN128, exact canonical FP4 decode and BF16 rounding, but separate native **raw packet+raw exponent loads** from their later decode/store: issue independent gate/up row packets before consuming any, ideally across current matrix work. Gate actual ISA issue-before-WMMA and delayed drains, resource/private changes, then full bitwise outputs and whole-pipeline ABBA. This targets measured serialization rather than another BM sweep. No speedup is predicted: prior compact wait-removal controls often improved sampled stalls without whole-op gain, and extra payload registers may hurt residency. Do not change the F32 levels representation/rounding merely to remove table loads without a separate exactness proof.

The old prepacket BM128 control is not a current-body test, but already showed only small/mixed whole-pipeline benefit. This trace alone does not justify repeating it. Native GU's full-run67.563s also limits any isolated improvement; this component cannot establish1000TPS.
