# Folded score LDS attention screen: rejected

This isolated source-copy prototype retains16 WMMA waves, Q tiles, PV accumulators and every score contribution. Lower8waves write an8KiB score-partial buffer, barrier; upper8waves add their original score accumulator to the corresponding lowerwave slot, barrier; the existing reduction sums8paired partials. F32 association changes to `(0+8)+(1+9)+...+(7+15)` and one block barrier is added per key stage. No storage precision, candidate map or mask changes. Production files remain unchanged.

Actual HIP function attributes and occupancy query confirm the intended capacity change:

| Variant | VGPR | Static LDS | Private bytes | Resident CTA/multiprocessor |
|---|---:|---:|---:|---:|
|Original split5|94|33600|0|1|
|Folded split5|100|25408|0|2|
|Folded split10|100|25408|0|2|

The controlled actual-TU executable rotates original5/original10/folded5/folded10 over5trials×10full-graph iterations. It covers48cases: q1/2/3 ×ratio1/2 ×selectionoverlap0/100 ×normal/highscores/sinkdominated/RoPE, plus60tiny0/1/16/17/31-row empty/sink cases. All numeric, independent double-softmax oracle, dispatch-counter and exact NaN-future isolation checks pass. Maximum unsplit delta NMSE8.43e-8/maxabs2.68e-5; independent-oracle NMSE<=5.79e-8. Oracle-independent figures exclude RoPE rows as in the prior split screen. No full-model quality claim is made.

Mean complete-graph event times, including assembly, dispatch gaps and merge:

| q | Original5 ms | Original10 ms | Folded5 ms | Folded10 ms |
|---|---:|---:|---:|---:|
|1|0.10444|0.08849|0.10433|0.08908|
|2|0.12311|0.12733|0.12200|0.12805|
|3|0.14211|0.15028|0.14270|0.16903|

Folded5 changes q1 by+0.1%,q2+0.9%,q3−0.4%. Folded10 improvesq1 by17.2% but regressesq2 by3.9%,q3 by15.9%. The occupancy increase is real but brings no material gain; the extra barrier/register costs are plausible explanations, not separately measured causal attribution. Reject folded LDS and further tuning.

Original10 improvesq1 by18%, but the absolute saving is only~0.016ms/layer,~0.64ms over40layers under this warm micro geometry. It regressesq2/3 and falls well below the requested~3ms/round benefit. Reject a production larger-partition policy based on this result. No further sweep is justified.

Raw960timing rows, resource queries and60tiny checks are in `docs/evidence/paged-attention-folded-lds-gfx1151.txt`. The final generic PASS label is inherited from the original split fixture; the emitted `folded`/`parts` fields identify actual tested modes. Local source copies/reproducer remain in `build/overlay/attention-folded-sweep/`, including the occupancy/spill early-rejection wrapper. The screen terminatedexit0 and released the shared GPU/build lock; the linear agent received the next slot. No production integration/default change occurred.
