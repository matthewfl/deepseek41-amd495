# Matched current-production attention: numerical pass, performance negative

Compile73530 and normalGDB71698 completed0. Exact current main two-pass header is hashed in plan; fused consumer native instruction words are identical to the195VGPR resource-qualified source, private/spill/scratch0. GPU union builder executes inside every candidate interval. Each256-pair GPU union/length/membership output was checked exactly against independent CPU sets. Same F16 packedQ and latentKV, F32sinks and output contract; common Qpack/output inverseRoPE excluded both. No naïve baseline or alternate prefetch kernel.

|Actual64K case,512queries|Baseline ms|Fused+GPUunion ms|Speedup|Fulloutput NMSE/maxabs|
|---|---:|---:|---:|---|
|Lowunion stream3/source2|5.903481|8.767521|0.673335|1.927e-8 /2.124e-6|
|Highunion stream2/source14|5.643951|11.142031|0.506546|1.895e-8 /2.059e-6|

All16,777,216outputs percase finite; independent32FP64 spots percase baselineNMSE1.233/1.710e-8 and candidate1.622/2.052e-8, maxabs≤6.152e-7. Four alternating~150ms HIPevent windows/arm are logged. No full-model quality or serving claim;195VGPR occupancy premise remains unproven. Coexisting diagnostic owners332,180,736B, not production admission.

The intended reuse mechanisms exist despite this negative result. AtT512, canonical Q matrix32MiB; baseline10keyCTAs/query issue about320MiB logical Q packet loads, whereas persistent-Q fusion avoids ten reloads (fragment lane replication means it is not necessarily32MiB source traffic). P is40MiB; eight PV dimension CTAs issue about320MiB logical P loads. Global F32scores80MiB write+read and F16P40MiB write are also removed. These are source-request models, **not measured DDR**; caches, WMMA replication and fused LDS traffic differ. Kerneltrace/ATT must attribute union builder versus consumer and remaining waits before assigning the cause. No further variant was attempted.
