# Q_B–attention fusion must preserve two different kinds of reuse

The current profile makes query expansion and fused attention consequential,
but combining their kernel names does not automatically remove either service
cost. This source-level gate identifies the conflicting tile ownership before
attempting a macro-kernel. It does not build or benchmark such a kernel.

Q_B is a BF16-input/F32-accumulation projection with a BF16-rounded result,
M32768,N2048,K1280. The retained rocBLAS launch has256 M tiles and16 N tiles,
corresponding to128×128 outputs per CTA. The current attention consumer instead
assigns **one query and all64 heads to one512-thread CTA**. Each selected F16
latent KV row is staged once for those heads, reused for both QK and PV.
The producer and consumer exploit different shared dimensions.

## Concrete fusion choices and their costs

| Ownership choice | Reuse kept | Cost that must be solved |
| --- | --- | --- |
| One query/all64heads, matching current attention | KV delivery across64heads | Query projection loses128-query weight reuse unless a separate producer supplies Q |
| One head/many queries, matching a dense tile | Q_B weights across queries | Separate head CTAs repeat the same query's KV delivery across64heads |
| All64heads and64queries together | Both dimensions conceptually | The BF16 Q plane alone is4MiB, far beyond workgroup LDS; accumulators/operand staging add further state |
| Separate dense producer with a global Q handoff | Current dense and KV reuse | Retains a materialized owner and synchronization; this is an edge/transport optimization, not deletion of the two matrix computations |

At2048 queries, the83,886,080-byte Q_B weight matrix names1,342,177,280 bytes
when read once per128-query tile. Reading it once per query names171,798,691,840
bytes:128x that logical weight traffic. This is not a claim that all those bytes
reach DDR; it identifies lost algorithmic reuse and added load/decode service.

For the full-validity raw128+selected512 attention fixture, current source names
655,360 KV payload bytes/query (640×512×2). Duplicating that work across64
single-head CTAs names41,943,040 bytes/query. Actual visible counts can be lower,
and caches can share physical reads. Neither caveat makes the extra instructions,
LDS publication and dependence management free. Query-specific selected lists
also prevent assuming that neighboring queries can simply share one key set.
The existing sparse-union attention control already measures a distinct attempt
at cross-query reuse; it must not be described as an untested shortcut.

The numerical boundaries also remain real: Q_B BF16 rounding precedes the
current F32 RoPE and F16 attention representation. Fusing stores may preserve
these operations in registers; multiplying matrices together or skipping a
rounding step would be a different numerical experiment.

## Decision

Do not start an all-in-one projection/attention kernel based only on avoided
materialization. It needs a specific distribution that retains useful weight
and KV reuse within legal register/LDS ownership, or a priced global handoff.
No such implementation is established by this source budget. These are costs
of the listed schedules, not a proof that every fusion is impossible.

The next bounded dense control instead preserves the existing graph boundary
and tests an already-written Q_B operand-delivery engine. The pinned upstream
128×96×64 kernel compiles to120logical VGPRs,32,256B LDS and no spills, with
next raw-buffer loads interleaved among24static WMMA operations. Its different
resource/schedule facts justify a **single fixed Q_B comparison**, despite the
previous256×192 output-B configuration failing its own adapter gate. This does
not reopen output-B or authorize a tuning sweep. Full F32 scratch, BF16 result
rounding and promotion remain charged before any performance decision.

Sources: `dense-qb-rocblas-att`, `current-production-fused64-att`,
`prepare-projection-attention-edge-gate`, `ds41-fused-union-resource`, the current
`fattn.cu` fused64 launch and the maintained external-Q_B compile receipt.
