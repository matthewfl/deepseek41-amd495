# After key-first: work amplification dominates the architectural decision

Source/profile analysis only; no new kernel, compile or GPU. Current matched results and unchanged local numerical errors are retained in the parent receipt. The new packet ownership addresses an observed LDS-staging problem: old→new fused time improves strongly, but the current production comparison is only1.069× lowunion and0.836× highunion. The old-layout ATT does **not** establish the new layout's remaining critical PC.

## Actual executed work—not sliding-group proxies

These are256 fixed disjointpairs from each512row capture, not the earlier all-sliding distribution. IDs/hashes match the exact measured inputs. Raw union129 included separately. Fused uses key16 stages, not the Lt control's64padding.

|Per pair mean|Low stream3/source2|High stream2/source14|
|---|---:|---:|
|Actual union U|775.520|1023.727|
|Key16 padded U|783.063|1031.563|
|Stages|48.941|64.473|
|Fused WMMA instructions|25,058|33,010|
|Production QK+PV WMMA instructions|20,480|20,480|
|Issued dot amplification|1.2235×|1.6118×|
|Fused issued GFLOP/512queries|52.550|69.227|
|Observed fused whole-interval issued TF/s|9.487|10.245|

One fused CTA has16waves×(8QK+8PV)WMMA/stage; two CTAs/pair therefore512WMMA/stage. Baseline2queries×[(10QKCTAs×4waves×128WMMA)+(8PVCTAs×4waves×160WMMA)]=20,480. Each wave instruction has8192 dot FLOPs. Masks preserve selection but do not suppress these matrix instructions. Highunion has31.7% more stages than low; new fused interval is22.0% longer while production is roughlyflat. This is consistent with added rectangular work, not proof it is the sole cause.

## Source byte/instruction budgets

Baseline ideal KV global packet payload2.621MB/pair (QK and PV separately); fused1.604/2.113MB for low/high, because each32head-half CTA loads the common latent row once for both LDS views. These exclude IDs/membership, padding, cache service and transaction granularity: **not physicalDDR**. Fused still has two independent head-half CTAs, so it does not fetch each union row just once globally.

Current baseline QK reloads a32MiB canonical Q matrix ten times atT512 (~320MiB source packet loads). Fused retains Q but WMMA lane replication still matters. Baseline PV reloads40MiB P through eight dimension CTAs (~320MiB source payload); fused eliminates globalP and F32scores but moves communication into LDS.

F32 partial scores per fused CTA/stage:16KiB write plus three other-wave reads per element=48KiB,64KiB total. Across two CTAs and all stages this alone is6.415/8.451MB LDS payload per pair. K/V tile stores are32KiB/CTA/stage; each wave loads eight32B K-fragments and eight32B V-fragments across32lanes, totaling256KiB/CTA/stage of fragment reads. Membership/normalization adds further LDS/VALU/control. These are source operation budgets (compiler coalescing/replication differ), not time fractions. The current exact-source pitch remains24/520; key-first fixes address concentration without removing this communication.

Old-layout ATT established dominant posttranspose LDS drain and packet/ID return waits; it cannot be reused to say the corrected consumer is still bank-conflict-bound. Registers193/private0/scratch0 remain near the192two-CTA premise, but actual residency is unmeasured; earlier selected-SIMD concurrency8 is not an occupancy-cause proof.

## Can exact mask skipping halve the stage?

An intentionally optimistic arithmetic-only calculation scales **every** fused cost by1/amplification: low5.539/1.2235≈4.527ms, high6.757/1.6118≈4.192ms, versus production5.924/5.647 (~1.31/1.35×). This is **not a rigorous speedup cap or lower bound**: a new algorithm changes overhead and utilization. It shows why simply removing masked dots at today's efficiency is insufficient to promise2×.

Exact sparse intersection/unique-key scheduling could avoid zero-membership work: common keys serve both queries, unique keys only their owner. But current WMMA columns are2queries×8heads; dropping one query leaves eight useful columns in a16column instruction. Packing16heads of the one active query instead changes accumulator ownership and retainedQ fragments. It needs separate tiles/partial outputs and softmax-state merging, or larger per-wave state; it is not a free conditional around the current WMMA. Group4 increases amplification further. No evidence supports a large implementation for that mechanism now.

Full-family150.958s half-target75.479 leaves48.017s after unchanged Qpack14.719+other12.743, versus current QK+softmax+PV123.496s:2.572× on that subset is required. The matched controls are64K only, not the full history mix. Local1.07× or hypothetical1.3× does not close this budget.

## One materially distinct source candidate: single-query all64-head fused

Map one CTA's64 columns to **one query×64heads**, four16-head groups; four dimension128 waves/group,16waves/512threads. Keep the one latent packet→K+V path, F32 partials/max/den/output and F16 Q/KV/P. No union builder or zero-membership work; exactly40key16 stages. Same nominal persistentQ64words+O64words and57.6KiB LDS. Removing pair membership/two-query address state may cross193→≤192, but only actual compiler resources and residency can establish that.

This is **not** a rename of old production `HEAD_GROUPS=4`: the old kernel used all16 D-split waves sequentially for each headgroup,16-way partials and serialized head softmax. Here four headgroups run concurrently with4-way partials and distributed lane softmax, as the new fused consumer already does. Earlier single-query local-fullscore retained all640scores in LDS and used a different schedule; no fullscore owner is proposed here.

The proportional arithmetic estimate predicts merely~1.3× at current efficiency. A substantial win would require additional lower communication/control and better achieved residency; it is a plausible bounded architecture discriminator, **not a supported2× forecast**. Source-budget first and a single fixed compile gate would be appropriate only if root approves. Do not implement headgroup/padding sweeps. Otherwise the correct decision is to stop: current evidence contains no demonstrated route to halve full attention at unchanged selection/precision.
