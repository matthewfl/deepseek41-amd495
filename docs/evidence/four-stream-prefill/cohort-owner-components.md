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

## Actual packed producer and complete execution producer

The next source revision calls `deepseek4_define_packed_prefill_ffn` for every
production layer using four512-row external boundary views and independent
per-member, per-layer journal views. It measures actual graph reservation,
all-temporary allocation bound, metadata, node count and backend pool request.
The descriptor-only shared ownership token cannot authenticate runtime replay
or expert residency and is never used for numerical execution.

`size_startup_prefill_cohort_working_set` separately includes ordinary512-row
prefill through the full401408 history. Its execution formula is:

```
max(bounded_cohort_prefill, full_history_ordinary512_prefill)
+ shared_HC_once + full_gathered_fallback_nonpool
+ union_kernel_pool + immutable_Engram +1GiB platform +256MiB replay
```

Canonical401408×4 paged payload, checkpoint planes, fixed transport and the
signature slab remain separate fixed startup buckets. This producer does not
publish admission fields. The max between prefill modes requires the same
ONE bank stager generation and physical child-owner retirement before another
mode enters. Every member's prepared attention graph arena must be fenced and
retired after copying its boundary before preparing the next member or packed
FFN. Every HC-post arena must likewise retire before reuse. Persistent KV and
index-selection carriers must survive these retirements; use the existing
`deepseek4_release_retry_scratch`, not `deepseek4_release_image_scratch` which
deletes the selection owner.

Retiring only graph arenas is insufficient for switching to a full-history
ordinary stager: ALL bounded member histories must first publish/import and
retire. In-cohort serial fallback instead reuses existing bounded member
caches; the shared phase includes the bounded ordinary FFN maximum for this
case. No mixed packed subwidth family or runtime coordinator is qualified by
the initial four512-row packed receipt.

Source added while the live SDK control holds the shared lock; compile,
metadata results and physical baseline fit remain pending that control's end.


## Actual metadata receipt

The fresh paired main owner fixture passed under the shared lock after build
52187 and fixture rebuild50443. See `cohort-owner-512-components.log` and JSON.
It reports execution floor10,473,164,800 bytes and fixed+execution bank
15,708,229,632 bytes. With the unchanged8GiB guard, post-weight availability
must be at least24,298,164,224 bytes (future nonworkspace is separately added).
The prior SDKv2 full-baseline sample had31,414,222,848 bytes available: a
historical comparison margin7,116,058,624 bytes. This is not new physical
admission; a fresh launch still must pass actual readmission.

The packed graph has105 nodes,627,154,944 arena bytes and833,183,744 bytes in
the conservative all-temporary bound. Serial512 attention dominates the shared
phase at1,057,656,832 bytes; no2048-row attention arena was charged. The total
cohort prefill is4,633,595,904 bytes versus ordinary512 full-history prefill
4,619,415,552 bytes. Actual member and coordinator controls contribute16,384
and4,096 page-aligned bytes, respectively; packed metadata is32MiB.

The runtime coordinator also permits cancellations and tails, producing1..4
segments and6..512 rows. This receipt alone covers only four uniform512-row
packed graphs. Those additional packed shapes require a source-derived bound
or further metadata qualification before enabling that runtime family. A
serial fallback must reuse bounded member histories, not create a full-size
ordinary cache while other cohort histories remain live.


## Exhaustive uniform active-member qualification

The initial uniform512-only limitation above is superseded by the receipt in
`cohort-owner-uniform-family.log` and JSON. The actual forty layer bindings
form one identical allocation metadata class. The identity includes tensor
owner/external classification, operation/type/flags/dimensions/strides/params,
view offsets, source DAG aliases and every FFN weight used by any row branch.
Names, payload addresses and contents are excluded. Capture journals use the
first real image within each independent full-member plane: changing the
external image offset changes neither its I64 view shape nor its allocation-
free capture operator. No runtime journal addressing is changed.

For each model metadata class, the producer queries the actual GGML allocator
and backend pool for EVERY uniform width6..512 and active-member count1..4.
There are2028 family members per class; the forty initial endpoint bindings
plus2027 remaining cases produce2067 measured graphs for this model. More
than four metadata classes fails closed. This is finite exhaustive sizing,
not a claim that a library's workspace is monotonic in query width.

All maxima and the bank floor remain unchanged. Maximum graph nodes are109,
including the actual additional boundary views. Private source objects and
the metadata runner were compiled/linked under the shared lock against the
paired main52187 common archive and GGML libraries. Session17085 passed; it
allocated no weight or tensor payload and executed no numerical kernel.

The coordinator must enforce uniform EFFECTIVE nonzero FFN slices before GPU
work. Zero slices are KV-only/empty and create no packed operator. Widths1..5
and heterogeneous slices remain excluded. These metadata results qualify
allocation bounds only; actual numerical coordinator fixtures and fresh
physical baseline admission are still separate requirements.
