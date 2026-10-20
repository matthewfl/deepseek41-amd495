# Resident coverage and native-engine handoff

The common inference path must never load an expert from storage. Every routed
expert requires an executable resident baseline. Upgrades load in the background,
and a ready upgrade can replace the baseline only at a precision boundary.
Ordinary budget contraction protects baselines; verified severe host pressure can
fully evict cold, rare experts, after leases and GPU events retire.

`GpuExpertPool.coverage.admit(versions, required_keys=...)` atomically validates
complete ready coverage and its expert-byte budget. It does not load weights,
assert quality, reserve other model memory, or turn a mapped pageable file into
pinned storage. The separate host-memory admission/pinning layer must succeed too.
`coverage.snapshot(manifest_snapshot)` returns a closeable snapshot handle that
selects ready preferred versions or baseline versions without IO. Retain that
handle for the entire forward/speculative transaction and all its replay. Changing
precision on a cache miss inside a saved transaction would violate correctness.
Snapshot construction does not allocate 15,360 per-expert lease objects: baseline
allocations share a coverage guard; only upgrades get individual leases.

`coverage.observe(accepted_keys, request_id=...)` records frequency, recency and
last request. Only accepted routes belong here; speculative rejected rows must
not be counted. `handle_memory_pressure(severe=True,target_bytes=...)` first trims
unprotected allocations, then ranks baseline victims by recent use, lifetime
frequency and last use. Ordinary pressure never removes baseline coverage.
Severe eviction deliberately invalidates complete coverage; snapshot admission
fails instead of silently blocking inference on disk. Reload can happen outside
inference and `restore_ready()` revalidates completed recovery. Serving admission
must pause incomplete requests or expose explicit degraded/recovery state.

These APIs are control-plane groundwork, not an enabled native-engine default or
a throughput result. The current native-only streaming model remains unchanged
until its owner explicitly admits and binds coverage. Existing background
VersionTransitions now requires the previous version to be resident whenever
coverage is enabled; target staging remains on the background worker.

## Fit and existing codecs

Main MoE matrix count is 40*384*3*(5120*2304) = 543,581,798,400 weights.
Payload-only estimates, before model, KV, MTP, graph/workspace, allocator, pinning
and OS reserves:

| Format | Stored bits/weight | Main expert GiB |
| --- | ---: | ---: |
| Native FP4 + E8M0/32 | 4.25 | 268.9453 |
| ROCmFP2S | 2.5 | 158.2031 |
| IQ2_XXS | 2.0625 | 130.5176 |
| IQ1_M | 1.75 | 110.7422 |
| IQ1_S | 1.5625 | 98.8770 |

158.2 GiB plus native MTP7.4 GiB and dense9–9.8 GiB leaves only about12.5 GiB
on187.9 GiB physical RAM, before KV/graphs/OS reserve. A pinned all-FP2S baseline
cannot be assumed safe. IQ1_S leaves roughly71.8 GiB before KV/graphs/OS and hot
upgrades, but needs new integration and quality evaluation.

Existing ggml CPU encoders/decode functions and HIP `vec_dot_iq1_s_q8_1` /
`vec_dot_iq2_xxs_q8_1` in `ggml-cuda/vecdotq.cuh` already exist in the Lucebox
vendored ggml. `mmvq.cu` selects them for the corresponding tensor type and has
expert-ID dispatch. The Lucebox qtype106 mixed kernel instead assumes10bytes/32
weights, two four-level codebooks, and per-expert mode0/1: it is not IQ1_S and
cannot consume IQ1 bytes by changing a precision flag.

Reuse those established codecs and kernels through explicit per-expert format
metadata. A mixed descriptor needs payload pointer, format, scale/codebook
metadata, generation and retained allocation ownership. A ready-only swap must
keep the old descriptor/allocation alive through any outstanding graph/replay.
A full fallback deployment is experimental until quality is evaluated. Existing
`records/low-tier-codec-expanded-screen.json` shows IQ1_S weight reconstruction
NMSE~0.2414 on nine8-row slices, vsFP2S~0.0925. It is not token disagreement or
full-expert quality. Existing IQ2 complete-FFN results are already negative versus
the present local0.05gate; do not repeat them and claim a new qualified baseline.

CPU state tests: `PYTHONPATH=python .venv-reference/bin/python
 tests/check_resident_coverage.py` checks atomic coverage admission/budget failure,
ordinary trim protection, upgrade snapshot ownership, fallback selection,
severe-only cold eviction, and GPU-event safety using synthetic pool state.
No GPU performance claim follows from those tests.
