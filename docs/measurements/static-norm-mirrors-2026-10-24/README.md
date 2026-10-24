# Exact static norm mirrors (opt-in)

`LUCE_DS41_STATIC_NORM_MIRRORS=1` creates loader-owned F32 copies of an exact-name allowlist of immutable, contiguous, one-dimensional BF16 norm weights. Original GGUF descriptors and payloads remain unchanged and resident. Derived entries are appended to the ordinary weight-buffer plan: padded payload is included in total_buf_size before physical admission; context headers, additional planning entries and maximum conversion staging are also charged to the weights ledger. No mandatory or optional capacity is increased.

The final binding pass visits original tensors first and appended mirrors last. Runtime norm pointers therefore use F32 while authenticated GGUF metadata still resolves the original BF16 tensors. Graph owners retire before mirror metadata and weight buffers. Prepared metadata-only sizing continues to use original cast-inclusive graphs, conservatively reserving that workspace. Dynamic activation BF16 rounding and all matrix products remain unchanged. No extra RMS/MUL fusion is claimed.

Official source header inventory has 173 matching vectors, 570880 elements: 2,283,520 additional raw F32 payload bytes before backend padding. Parent independently checked this exact allowlist: all source values finite, no subnormals, range −.625 to 6.625. The existing trace suggests an optimistic ~0.8–0.9 ms/round constant-cast ceiling, not an end-to-end speed measurement.

Maintained target `ds41-gpu-static-norm-mirror` passed against the actual modified loader object, linked with current root libraries read-only. Fixture assertions were enabled explicitly with −UNDEBUG. It checks every finite BF16 encoding plus infinities/±0 against the actual GPU cast bitwise, q3 RMS output equality, original weight readback unchanged, and static cast count 3→2 while both dynamic cast nodes remain.

A tiny 3.7 MB GGUF exercises the actual loader OFF and ON: original norm descriptors remain BF16, bound runtime norms become F32 only ON, both share the existing planned owner buffer, uploaded values match exact widening, an existing F32 norm is not mirrored, and both load/free cycles complete. It reports 2 mirrors, 2168 padded payload bytes and 6376 metadata/plan/staging bytes. This does not exercise full adaptive physical admission or model quality; root native/metadata tests and normal qualification remain required.

Artifacts: `/home/llm-server/.cache/ds41-runs/static-norm-mirror-v1`; fixture.log is copied here. Build-provenance.json records exact isolated compiler/link arguments. Reproduce under the shared lock:

```sh
flock /home/llm-server/.cache/ds41-gpu.lock build/server/ds41-gpu-static-norm-mirror
```

The experiment remains default OFF. No full target model was loaded for this fixture.
