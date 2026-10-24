# Exact static norm mirrors (opt-in)

`LUCE_DS41_STATIC_NORM_MIRRORS=1` creates loader-owned F32 copies of an exact-name allowlist of immutable, contiguous, one-dimensional BF16 norm weights. Original GGUF descriptors and payloads remain unchanged and resident. Derived entries are appended to the ordinary weight-buffer plan: padded payload is included in total_buf_size before physical admission; context headers, additional planning entries and maximum conversion staging are also charged to the weights ledger. No mandatory or optional capacity is increased.

The final binding pass visits original tensors first and appended mirrors last. Runtime norm pointers therefore use F32 while authenticated GGUF metadata still resolves the original BF16 tensors. Graph owners retire before mirror metadata and weight buffers. Prepared metadata-only sizing continues to use original cast-inclusive graphs, conservatively reserving that workspace. Dynamic activation BF16 rounding and all matrix products remain unchanged. No extra RMS/MUL fusion is claimed.

Actual loading selected 169 one-dimensional vectors, 488960 elements: 1,955,840 additional raw F32 payload bytes before backend padding. The earlier 173-tensor inventory incorrectly included four Engram norm matrices shaped [5120,4]; these are correctly excluded by the one-dimensional rule. Parent independently checked the selected source values: all source values finite, no subnormals, range −.625 to 6.625. The existing trace suggests an optimistic ~0.8–0.9 ms/round constant-cast ceiling, not an end-to-end speed measurement.

Maintained target `ds41-gpu-static-norm-mirror` passed against the actual modified loader object, linked with current root libraries read-only. Fixture assertions were enabled explicitly with −UNDEBUG. It checks every finite BF16 encoding plus infinities/±0 against the actual GPU cast bitwise, q3 RMS output equality, original weight readback unchanged, and static cast count 3→2 while both dynamic cast nodes remain.

A tiny 3.7 MB GGUF exercises the actual loader OFF and ON: original norm descriptors remain BF16, bound runtime norms become F32 only ON, both share the existing planned owner buffer, uploaded values match exact widening, an existing F32 norm is not mirrored, and both load/free cycles complete. Its historical log reports 2 mirrors, a 2168-byte net weight-plan delta and 6376 metadata/plan/staging bytes; the two F32 vectors themselves contain 2048 raw bytes. This does not exercise full adaptive physical admission or model quality; root native/metadata tests and normal qualification remain required.

Artifacts: `/home/llm-server/.cache/ds41-runs/static-norm-mirror-v1`; fixture.log is copied here. Build-provenance.json records exact isolated compiler/link arguments. Reproduce under the shared lock:

```sh
flock /home/llm-server/.cache/ds41-gpu.lock build/server/ds41-gpu-static-norm-mirror
```

The experiment remains default OFF. No full target model was loaded for this fixture.

## Normal qualification and log precision correction

The normal 64K run `decode17-b2-qcap3-norm-signature-normal-v1`, source 840206f, completed at 517.2619 prefill TPS, 16.849982 cold decode TPS and 20.955992 continued decode TPS. It did not meet the joint 17 TPS goal; the contingent manual preset remains unmerged. This joint run also includes the replay-signature optimization, so it does not isolate a norm-mirror speedup.

The historical full-run field `payload_bytes=1955724` was the net total weight-plan delta **after** chunk replanning, not raw mirror payload. It includes a −116-byte change in old-plan padding. Existing logs are preserved. New logs distinguish `raw_payload_bytes` (exact F32 tensor bytes), `admitted_plan_delta_bytes` (added payload/alignment in the plan used before admission), and signed `weight_plan_net_delta_bytes` (final plan minus the pre-mirror plan). This correction changes only measurement bookkeeping and labels; allocation, conversion and graph arithmetic are unchanged.
