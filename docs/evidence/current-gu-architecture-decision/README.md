# Current GU counters: architectural decision

CPU/source review only; no build or GPU run. Counter inputs are the four finalized hist/uniform GCEA/SQ CSVs in `~/.cache/ds41-runs/current-hist-gu-profile-v1`, using current d42/c382 selector and the nominated historical 8,192-token q/format case. BIG work differs between arms; equal total compact routes does not mean equal BIG work.

|Matched GCEA pass|Histogram|Uniform control|
|---|---:|---:|
|Useful BIG dot TFLOPs|1.6830|1.8592|
|16-row padded issued TFLOPs|1.7417|1.9871|
|Duration ms|93.8272|99.9555|
|Useful TF/s|17.94|18.60|
|Issued TF/s|18.56|19.88|
|Read requests ×32, GB|6.1327|5.3427|
|Write requests ×32, GB|0.1872|0.2005|
|Read request bytes / issued WMMA|28.84|22.03|

The histogram requests 1.31× more bytes per issued WMMA. This establishes roster sensitivity in this request domain, not DDR saturation, latency, cache misses or exclusive decoder cost. SQ is a separate pass with its own duration; its aggregate instruction events cannot be converted into decoder-only cycles or GPU utilization. The previously reported 18.56 TF/s numerator is issued padded work, not useful dots.

## Asynchronous flags are not supported as the next build

The retained [NT640 timeline](../compact-gu-wave-specialized-probe/nt640/att/README.md) already demonstrates next-bank producer/current-bank consumer overlap. Producers have median 4,914.5 stage ticks outside the common barrier and only 51 barrier ticks; consumers have 2,833 outside and 2,205 at the barrier. These are role medians without paired CTA IDs, not exclusive wall budgets. They locate late producer delivery, not a large producer wait at the rendezvous. Removing consumer waiting does not supply the producer's missing throughput. Current counters do not isolate cross-producer arrival skew or show that asynchronous flags would improve this critical chain by 20%.

Local HIP headers expose workgroup scope 3 and scoped atomic load/exchange/fetch-add with explicit memory-order parameters (`amd_hip_atomic.h`, around lines 48–52, 65–76, 218 and 371). This establishes a source interface, not a correct subgroup publication protocol or emitted acquire/release ordering. A future protocol would need every writing lane's LDS writes ordered before publication, all consumer reads retired before overwrite, epoch/ABA handling, and residency/forward-progress proof. A single lane's release is not a substitute for collective visibility. No such implementation or compile is warranted here. Safe existing two-bank storage remains 61,440 B; 54 KiB assumes an invalid stride for existing uint4 accesses.

## Signed-byte weight predecode is not an evidence-backed escape

No completed exact per-weight signed-int8 GU cache was found. Closely related controls are already qualified negatives:

- [Nibble representation](../iq2-nibble-qualified/README.md): predecodes grid/sign into register-selected signed-level codes and exact F32 scales, removes consumer global table dependencies, retains multiply/RNE; complete FFN 235.522 → 239.455 ms including packing.
- [BF16 magnitude tables](../iq2-bf16table-qualified/README.md) and [coalesced tables](../iq2-bf16table-aosoa-qualified/README.md): remove consumer multiplication/RNE too; both lose complete-FFN gates including packing. Coalescing materially reduces requests without producing a win.
- [Signed-grid LUT](../iq2-signed-grid-measured/README.md): a 512 KiB global signed-F16 lookup, not a full weight shadow; also slower.

An exact signed-byte block can store 256 values in {±8, ±25, ±43}, original F16 base bits and eight scale nibbles in an 8-byte padded header: 264 B versus canonical 66 B. The consumer must retain canonical F32 scale construction, multiplication and BF16 RNE, including signed-zero behavior and exceptional fallback. The older grouped-FFN signed-byte audit concerns a Q8 integer/division path and is not a current BF16-WMMA timing result.

For the actual histogram's 171 compact BIG experts / 352 N descriptors, average reuse is only 2.06 N tiles per expert. Original GU payload is 1.040 GB per active set and 2.141 GB repeated across N tiles; signed-byte storage would be 4.160 GB and 8.564 GB respectively, before unchanged activation delivery. A transient predecode additionally reads the 1.040 GB originals and writes 4.160 GB. These are representation payloads, not measured requests or DDR. The earlier nibble control had more favorable selected hot-expert reuse and a smaller representation yet no complete gain. Persistent all-layer retention is not admitted: a uniform 376-compact-expert ×40-layer illustration adds 274.445 GB beyond canonical GU storage, with version/lease invalidation still required. A bounded scratch group avoids whole-model retention but does not erase its conversion/write/read cost.

**Decision: no asynchronous-flag or signed-byte-cache build is justified by the current evidence.** This is not a mathematical impossibility or universal rejection. The missing mechanism evidence is a measured, substantial current-selector consumer benefit after paying the changed representation/delivery and owner costs; neither low request GB/s nor aggregate SQ counts supplies it. Do not launch another source alternative merely because that evidence is absent. The larger system goal remains active, but these specific branches are closed without a new qualified mechanism.
