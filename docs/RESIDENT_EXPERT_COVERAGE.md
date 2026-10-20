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

## First native IQ1 bridge

`native/ds41_iq1_projection.cuh` reuses the original ggml
`vec_dot_iq1_s_q8_1` and its grid tables. Its Q8_1 input conversion adapts the
existing ggml quantization arithmetic with source attribution. The header offers
a one-token GPU-ID projection accepting per-expert payload pointers and format
bytes; format1 selects IQ1_S, all other formats leave their output slots alone.
This allows a mixed dispatcher to submit each implementation without CPU route
readback. This initial bridge does not yet implement FP4 dispatch or install an
engine registry; the native decode agent owns that integration.

Input/output are F32, strides are element counts; input_rows1 shares gate/up
activation across6 routes, input_rows6 gives route-local down inputs. Scratch is
`input_rows*(columns/32)*36` bytes. The packed IQ1_S projection uses50bytes per256
weights (half block scale +32 index bytes +16 high/scale bytes), rows contiguous.
Actual gate/up2304x5120 payloads are2,304,000bytes each; down5120x2304 is also
2,304,000bytes, totaling6,912,000bytes per expert. An expert's three projections
require separate pointer descriptors and declared geometry. The caller must keep
payloads/descriptors/scratch alive through stream completion and freeze the
selected descriptors through graph launches and any speculative replay.

`experiments/check_iq1_route_bridge.py` encodes synthetic matrices using the
existing ggml IQ1 encoder, dequantizes with the existing decoder, and compares
GPU projection to a CPU oracle including the original Q8_1 sum correction.
The six-route fixture tests shared/route-local input, padded input/output strides,
repeated/permuted GPU IDs and mixed-format slot preservation. Max absolute error
is about2.7e-5, within F32 accumulation tolerance; output slots for other formats
and padding retain their sentinel exactly. Evidence:
`records/iq1-route-bridge-six.log`. This proves a small operator interface; it
proves neither real-model quality nor end-to-end speed.

## Native FP4 hot expert FFN bridge

`native/ds41_native_fp4_ffn.cuh` includes and calls the existing runtime
`src/hip/routed_gemv.hip` flat-fold fused gate/up and down kernels; it does not
reinterpret official weights as ggml MXFP4 or an integer codebook. The source
pointer table is `[6,experts]` in order `w1,w3,w2,s1,s3,s2`, with a single immutable
expert version owning all six canonical arrays. Native weights are packed
adjacent E2M1 nibbles, separate E8M0 one byte per32 weights. The format array uses
4 for native FP4,1 for IQ1,106 for learned FP2. Non-native output slots are left
unchanged; GPU route IDs gather the selected native pointers without host reads.

The full-FFN bridge accepts one F32 token and F32 route weights. It casts input
to BF16, applies the official FP8/E8M0-per32 activation quantization, and restores
the BF16 quantized activation consumed by the existing kernel. Gate/up projections
round to BF16, clamp at10, then apply SwiGLU and **routing before the down
projection**. Hidden state rounds to BF16, is activation-quantized again, and
native down output rounds to BF16 before conversion to F32 for the caller.
These output contributions are already route-weighted: a mixed engine must not
multiply routing weights again. Mixing this path with the original fast-engine
post-down weighting requires explicit separate orchestration.

There are five GPU launches: pointer gather/input quantization, existing fused
GLU, hidden activation quantization, existing down projection, output conversion.
Scratch is explicit: `6*routes` uint64 descriptors and BF16 buffers of lengths
`dim`, `routes*inter` twice, and `routes*dim`. Each allocation and all six source
pointers remain live through stream completion and speculative replay. The header
currently includes the original `.hip` source, so integrate once per translation
unit and avoid additionally linking duplicate legacy exported entry points.

The synthetic six-route mixed-format fixture matches the canonical NativeExpert
oracle exactly on all tested BF16 values. Actual official layer36/expert76 at
5120/2304 matches all5120 output values exactly for each of6 distinct routing
weights. HIP graph capture/replay of this full bridge also reproduces outputs
exactly. This is a bounded operator/replay qualification on one actual expert,
not full-model quality or throughput. Evidence:
`records/native-fp4-route-bridge{,-real,-real-graph}.log`.

### Resident IQ1 full geometry timing

One bounded30-sample GPU event screen uses six unique physical expert allocations
per projection, totaling13,824,000 packed bytes. Encoded synthetic row patterns
are duplicated into full allocations to avoid model loading or large conversion.
Gate/up2304x5120 quantization+projection median is0.07330ms; down5120x2304 with
six route-local inputs is0.09496ms. Thus40*(2*gate/up+down) would sum to9.66ms
of these kernels. This excludes nonlinearities, route reduction, all other model
work and whole-engine dispatch; it is **not** an end-to-end TPS result. The test
also validates actual input K values against the existing CPU codec oracle.
The longer-K F32 reduction comparison uses absolute tolerance2e-4 (relative2e-5),
versus2e-5 for the initial512-wide fixture; the overly tight initial oracle
failure is retained. No precision/kernel changed to pass that tolerance.
Evidence: `records/iq1-route-bridge-{up,down}-shape.log` and retained
`records/iq1-route-bridge-up-tight-oracle.log`.

## Existing bootstrap base: IQ2_XXS gate/up and Q2_K down

The locally available `DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf` already
contains main gate/up type16 (IQ2_XXS) and down type10 (Q2_K). No giant conversion
is needed to exercise that baseline. The same explicit projection bridge now
provides `launch_iq2` and `launch_q2_k`, reusing original ggml
`vec_dot_iq2_xxs_q8_1` and `vec_dot_q2_K_q8_1`. IQ1, IQ2 and Q2_K formats remain
explicit1/16/10; the per-expert format must be stored per projection, because
bootstrap gate/up and down have different encodings.

| Projection storage | Actual bytes/expert/projection | Complete main MoE GiB |
| --- | ---: | ---: |
| IQ2_XXS all three | 3,041,280 | 130.517578 |
| Q2_K all three | 3,870,720 | 166.113281 |
| Existing IQ2_XXS gate/up + Q2_K down | 9,953,280 total | 142.382812 |

The IQ2 block contains66bytes/256weights; Q2_K contains84bytes/256weights. No
checkpoint bytes are interpreted through a different codebook. Q8_1 conversion
is the same explicit caller-owned workspace as the IQ1 bridge. The scalar IQ2
oracle includes the existing ggml integer division/truncation before scale;
Q2_K compares to CPU dequantized weight products using reconstructed Q8 inputs.
Both pass synthetic actual input geometry and actual GGUF layer36/expert76–78
nine-row slices, with6GPUroutes, shared or route-local input, repeated/permuted
IDs, padded strides and preservation of other-format output slots. Payload slice
SHA256 hashes are included; whole giant checkpoint hashing is unnecessary.
These are format/operator compatibility checks, not quality approval.

A single bounded30-sample synthetic resident physical-shape screen measures
IQ2 gate/up0.09468ms and Q2_K down0.12554ms with6unique full-sized expert
allocations. Forty times two gate/up plus down sums to12.60ms, excluding
nonlinearities, reduction and the rest of the engine. This is not model TPS.
The existing bootstrap's model quality and full engine performance still require
qualification. No automatic policy is allowed to label this baseline approved.

Hot native FP4 cache admission must add the full18,800,640bytes/expert while the
compact fallback remains resident. Counting only the difference between native
and compact payload would undercharge memory. With142.38GiB base,7.39GiB MTP,
9.17GiB dense,10GiB work/KV and12GiB OS reserve, only~6.9GiB remains of187.9GiB
physical RAM, before allocator extra charges; roughly390 fully additional native
experts is an upper bound. All-IQ2 reduces the baseline by11.87GiB but requires
conversion of the down matrices and fresh quality/provenance checks.

Evidence: `records/{iq2,q2k}-route-bridge-{up,down}-shape.log` (respective valid
geometry); `records/{iq2,q2k}-route-bridge-bootstrap.log`;
`records/iq-bridge-v3-iq1-regression.log`.
