# D512 prefill LDS row padding

The maintained WMMA kernel stages16 F16 KV rows at a1024-byte pitch. Its
QK `load_generic` maps lane%16 to different rows at the same LDS bank index.
A16-byte pad makes the pitch1040 bytes, preserves the loader's16-byte
alignment contract, and spreads those vector loads across banks. AMD's
[RDNA3 ISA](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content)
describes64 DWORD banks per WGP; exact conflict service phases depend on ISA.

The patch changes only shared row addressing. Global tensor geometry, Q/KV
values, visibility, selected IDs, WMMA arithmetic, softmax and output indexing
are unchanged. All other specializations default to padding0. Production
selects padding8 only for contiguous F16,64 heads,indexed maskless attention,
2 head groups,16 waves,unsplit and512/2048 queries. No new user flag, global
packing, tensor owner, pool request or precision boundary is introduced.

The focused runner extracts the exact maintained kernel and only instantiates
padding0/8. It uses random queries/KV/sinks, independently varying sorted512
selections at64k/128k histories, and moving128-row raw windows. It checks every
output bitwise plus finiteness, then checks empty/partial16-key tiles and the
RoPE-off branches. Timing keeps forward/inverseRoPE enabled. See results.log
and JSON:1.23–1.24x, approximately19% kernel time saved. This is not a serving
TPS or whole attention-pipeline measurement. Full production dispatch/backend
compilation remains required before deployment.

```
flock ~/.cache/ds41-gpu.lock python3 bench/run_screen_attention_lds_padding.py \
  --build build/server --output /tmp/ds41-attention-lds --run
```

The first focused code-object inspection confirmed `ds_load_b128` QK reads,
unchanged WMMA/barrier instruction counts, no private spills, and LDS growth
33792→34048 bytes (VGPR162→163). Local raw ISA/resources are retained under
`~/.cache/ds41-runs/attention-lds-padding-v1`.
