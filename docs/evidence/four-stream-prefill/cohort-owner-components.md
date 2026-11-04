# Bounded cohort ownership checkpoint

This diagnostic API is not startup admission or an executing coordinator.
Configured paged capacity remains401408 tokens ×4 slots. The proposed fast
family admits fresh temporary histories only through131072 tokens, four
members ×512 rows; larger prefixes use the existing ordinary stager.

`deepseek4_size_prefill_cohort_owners` invokes the actual bounded-history
single-member metadata producer, then retains four private cache/selection
and transport owners. It exposes attention-only separately from ordinary
FFN maxima. The reusable phase is max(serial512 attention, actual packed2048
FFN, Engram), conditional on fenced retirement between phases. Missing packed
FFN metadata explicitly returns `complete=false`; no bank floor is authorized.

Tensor payload arithmetic (before backend rounding/metadata):

| Owner | Bytes |
| --- | ---: |
| One401408 dense cache |1289936896|
| One131072 dense cache |424861696|
| Four131072 caches |1699446784|
| Four persistent selection carriers |419430400|
| Four bounded caches plus carriers |2118877184|
| Additional collapsed input plus HC split |42139648|

Cache payload includes four compressed KV/index histories (three ratio2,
one ratio1), forty128-row raw rings, compressor state and HC state. Dense
capacity includes16 extra compressed rows per source. Selections survive
source-to-reader layers independently per member; one logical selection
carrier cannot be overwritten by the next member. Four bounded caches save
3460300800 bytes versus four full401408 caches. Versus the current single
full-cache plus single selection owner, the delta is724082688 bytes, before
additional member transport and retained boundaries.

The shared retained-boundary producer defines one F32[5120,total_rows] and
one F32[24,total_rows] owner, with disjoint member views. Canonical residuals
reuse existing per-member F32[20480,rows] transport after attention publication;
carried pre coefficients remain in existing CPU transport. Packed FFN output
must survive in its own phase arena through all member HC-post consumers.
Host accounting conservatively retains four readers/keys/control sets; no
unimplemented shared-reader saving is credited. Shared immutable HC mirrors
are reported separately once.

A universal paged alias is not available: general blocktables are fragmented
or shared, while dense compressed tensors require contiguous chronological
rows. Fresh staging seeds its complete prefix table before compute, permitting
a future conditional contiguous-private-page adapter, but ownership of the
extra16 compressed guard rows also needs proof. This checkpoint takes no such
alias credit and never duplicates the full canonical paged pool.

Validation: private graph-including owner fixture compiled and linked under
the shared lock. The mixed-width boundary-view unit check and metadata CLI
are included, but execution was deferred because the live512 SDK control
owns the lock. Next command, using the recorded AR environment:

```
flock ~/.cache/ds41-gpu.lock ds41-prefill-owner-sizing \
  PREPARED_TARGET.gguf state/checkpoint.sqlite --four-cohort-envelope 512
```

This
uses HIP allocator/device metadata only, with no backend initialization,
weight payload, stream, or kernel execution. The actual packed FFN receipt,
complete fixed+fallback+platform+kernel bank floor and physical baseline fit
remain outstanding; no complete admission or performance claim is made.
