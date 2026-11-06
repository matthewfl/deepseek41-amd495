# Actual GU LDS-local handoff control: negative

First qualified the split module runner with unchanged original candidate: the baseline loads its byte-identical qualified HSACO, all97/64/128 tails pass full raw-F32 G/U bit comparison,64FP64 spots/case and persistent protocol status. Its paired timing remains negative4.88391/6.52721ms. Session32294 terminal0.

The single local candidate then adopts exactly the integer9ba58a87 protocol: all producer lanes release locally and converge before leader relaxed arrival; aggregator all-lane acquire after broadcast, then all-lane release before leader ready-store; consumers all-lane acquire after ready broadcast and release after explicit LDS-read drain before leader retirement. Abort/error handling remains bounded. Geometry, codec, ascendingK16 order, data and output contract are unchanged.

Session55485 terminal0: all full/tail/FP64/status checks pass, outputs bitexact.191logicalVGPR,61,484B LDS,0private/spills/actualscratch. ISA removes normal-path gl0 invalidations and vscnt drains; the sole gl0 invalidate follows initialization. No actual local-version ATT was captured. The driver mistakenly retained its GDB stanza in the intended compile-only stage; execution completed before offline resource extraction. Subsequent resource audit passed; this process ordering is recorded rather than represented as a pre-run gate.

Four alternating warm windows give canonical4.98682ms/local6.37268ms,0.78253×. This remains22% slower in throughput than canonical. Comparing6.37268 to the earlier original6.52721 across separate runs is not a causal matched original-versus-local result; no wall improvement from wait removal is established.

The previous original ATT proves direct activation VMEM waits dominate immediate observed consumer stalls. It does not establish whether direct-load dependency, eight-way activation instruction duplication/cache behavior, or producer/consumer resource scheduling dominates this local version. Removing conservative handoff operations was insufficient to make the architecture competitive. Stop fence tuning; no production integration. A larger architectural change requires a new evidence-backed discriminator, not extrapolation from per-wave stall sums. No >2× opportunity is demonstrated here.

This cached-X rawGU control is not a completeFFN or serving benchmark. Immutable binary/source/library hashes, exact commands and full logs are retained in receipt.json and the referenced artifacts.
