# Gathered copy and synchronization audit

This is a CPU-only source/trace audit of the diagnostic 2026-10-22 decode17
baseline. It does not change execution or establish an untraced speedup. The
verified SDK clock is MONOTONIC_NS; the earlier RAW-clock window is invalid.
Machine-local inputs are `~/.cache/ds41-runs/decode17-baseline-profile/`.

Across 60 cold decode rounds, HIP API wall time averages 135.4 ms/round inside
6,528 `hipStreamSynchronize` calls. That is mostly overlapping GPU execution:
all calls shorter than 1 ms together account for only 2.96 ms/round; the 5,782
calls shorter than 50 us account for 1.90 ms/round. Removing fences cannot be
credited with the entire wait duration.

The resident expert-demand provider is not the source of these fences.
`ExpertDemandProvider::acquire` returns an empty lease immediately while the
baseline catalog has no missing groups. `ggml_cuda_demand_scope` fences only
when its miss-path lease is nonempty. That protection must remain for reclaimed
expert groups and demand loads.

Concrete repeated host fences come from rollback capture and restoration.
`DeepSeek4PagedMtpRollback::save` serializes each raw/compressor state plane and
each overwritten compressed/index row with `ggml_backend_tensor_get`. The CUDA
buffer getter issues an asynchronous copy on the per-thread stream and then
synchronizes it separately. Prefix restoration uses the corresponding setter
and per-plane fences. A future bounded batch-copy API could queue all validated
spans on the owning backend stream and fence once, keeping the existing admitted
storage, serialization offsets, accepted-prefix semantics and failure handling.
The trace suggests a few milliseconds of host-call savings, not a demonstrated
10 ms improvement. Output readback, observations and target commit also contain
completion fences whose GPU visibility/lifetime contracts must be preserved.

HIP memcpy API wall time averages 7.49 ms/round. Joining API intervals to the
innermost `ggml.dispatch` interval gives these averages:

| Origin | Calls/round | Host API ms/round |
| --- | ---: | ---: |
| Outside operator dispatch | 212.48 | 3.280 |
| CONCAT | 395.47 | 1.741 |
| CONT | 314.72 | 1.433 |
| CPY | 108.83 | 1.034 |

The remaining few calls lie in negligible categories. CONCAT and CONT frequently
issue multiple contiguous device copies; their API counts do not mean host
readbacks. Adjacent independent plain CPY nodes already have a backend batch
optimization, so adding another equivalent batch scan is unlikely to recover
this entire cost. Kernel launch API wall time is approximately 25.3 ms/round
under tracing. A material CPU improvement needs fewer dispatches or safely
amortized replay, rather than treating every synchronization as avoidable idle
work. No further graph optimizer change was made during the same-prefix grid.

## Cached prefix image ownership

`Ds4FusedVerifyCache::Extra` retains the admitted scratch owner. Both the state
and journal backend-buffer wrappers independently retain a shared owner in their
deleter payload. Request retirement can discard the session without freeing an
address still named by a cached graph. Shape keys include host/device state
pointers, stride, host/device journal pointers, journal layer size/count and
prefix count. A new scratch address creates a different key; the same address
cannot be recycled while an older graph retains its backing. Cache teardown
fences/destroys graphs before resetting their wrappers. No lifetime hole was
found in this source path.

## Indexer packing and source reuse

The former startup label `per_call_key_pack=1` was unconditional text and did
not describe exact-mode execution. It is now a policy label,
`binary_candidate_pack_enabled`, which is zero for exact mode. The pack graph
operator is constructed only after binary-candidate eligibility succeeds. No
pack kernel occurs in the verified exact-mode baseline trace. Its score kernel
accounts for 14.56 ms/round across 23.73 launches/round, consistent with eight
index sources times approximately three query rows; attention reader layers
reuse each source's selection rather than rescoring all forty layers.

Experimental binary packing stores four U32 sign words plus one F32 mean
absolute scale per 128-element key: 20 bytes/row, not another F16 key matrix.
It is an approximate candidate representation and is disabled in the qualified
exact profile. Persisting it would save no work in that profile. Exact keys
already live in canonical F16 compressed caches; source projection/score reuse
must preserve their original row ordering and causal frontier.
