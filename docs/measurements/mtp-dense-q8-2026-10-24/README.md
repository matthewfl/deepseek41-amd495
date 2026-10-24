# Diagnostic dense Q8_0 proposer artifact

The converter now accepts an optional destination type, `q4_k` or `q8_0`, preserving Q4_K as the default. Only dense MXFP8 tensors change; existing metadata values and all other tensor payloads remain untouched. It uses standard GGML quantization, 64-row streaming chunks, at most 32 CPU workers and atomic final rename after successful conversion. No target precision or serving default changes.

```
ds41-requant-draft NATIVE_MTP.gguf NEW_DRAFT.gguf 32 q8_0
```

Actual artifact: `/home/llm-server/.cache/ds41-runs/verify17-mtp-dense-q8/model.gguf`. Conversion took 7.542 seconds and changed exactly 25 dense tensors. The output is 7,968,079,872 bytes, versus native 7,950,516,228: Q8_0 is slightly larger, not a memory-saving claim. Decoded per-tensor NMSE is 2.94175e-5 through 3.70061e-5. These are weight errors, not target task-quality thresholds or proposal acceptance predictions.

Independent validation compared all GGUF metadata fields and tensor names/shapes. The 54 untouched MXFP4/BF16/etc payload SHA256s match native exactly; the adjacent JSON records them. Original native/Q4_K artifacts were not changed. Conversion and validation held the campaign flock; no GPU or full target load was performed.

The maintained `ds41-requant-draft-test` now exercises both formats, independent MXFP8 decode plus standard destination dequantization, exact reported squared-error/energy agreement, untouched bytes, metadata, overwrite/already-converted refusal, invalid destination type and nonfinite-source failure cleanup. Both pass: synthetic NMSE Q4_K=0.0023635, Q8_0=0.0000543589. The nonfinite fixture uses an invalid scale that actually decodes to infinity, rather than assuming a reserved code is propagated as NaN by this decoder.

The existing alternate-draft block screen can compare native and Q8_0 B2 on the same captured states with the unchanged tied BF16 head. All uncensored cases must be retained, with unknown conditional second labels reported as bounds. This converter evidence does not establish a performance gain or justify a full-model qualification by itself.
