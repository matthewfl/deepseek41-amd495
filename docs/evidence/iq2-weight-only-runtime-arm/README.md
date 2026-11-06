# Same-kernel compact GU weight-only attribution

One bounded diagnostic completed normally under root's shared-flock/GDB run
(session51409, inferior549849); no serving code changed. Reusing the first decoded
weight tile measured **2.040700ms versus2.928120ms**, ratio1.43486x and30.31%
lower complete-kernel latency in this fixture. All four alternating ABBA/BAAB
window comparisons agree:28.52–30.75% lower latency. Every reuse sample was
faster than every full sample. This identifies substantial **in-context combined
weight delivery/decode/LDS-publication headroom**, without identifying which
part dominates or supplying a deployable improvement.

## Exact controlled difference

[Generator](../../../bench/prepare_iq2_weight_reuse.py) copies the current
production `mmb_tile_gemm_glu` and real `build/server/compile_commands.json`
flags, including IQ2_PREFETCH, PAIRED_K16_LOOP and PAIRED_SHORT_A. Private source
retains the complete dependency/helper prefix through routed GU, avoiding
unrelated production dispatch instantiations. BM128/BN128/WTM32/WTN64,
K5120, ascending K16 order, DS4 clamp/SwiGLU and F32 output are unchanged.

Both arms call **one compiled `diagnostic_gu(..., bool reuse_weights)` entry**:

- Arm0 loads raw IQ2 packets, decodes and publishes Ag/Au every K64 stage.
- Arm1 performs those weight operations at stage0 only, then reuses Ag/Au.
  Both arms still read actual varying activation rows and write Bs every stage;
  WMMA fragments, accumulators, stage barriers and output order are shared.

Each gate/up IQ2 row repeats its first valid64-weight packet across all80
K64 stages, including the scale and each64-value packet's scale/sign fields.
Activation words remain independently generated across K. This differs from
[old PRELOADED](../iq2-gu-ablation/README.md), which also skipped activation
staging and used separate compiled specializations. It also differs from
address-alias controls, which still decoded every stage. It implements the
[narrower comparison](../iq2-mixed-instruction-roof/feasibility-followup.md)
without introducing a new codec or pretending a register-only mix is faithful.

## Compile/ISA and correctness gates

Both runtime arms have253 logical VGPRs,55,296B LDS, scratch0,256 threads;
production compact IQ2's emitted reference also has253 logical VGPRs. Runtime
HIP attributes report253 registers,55,296B shared, local0 and one active block/CU.
These attributes do not establish actual occupancy or concurrent residency.

The frozen assembly's runtime flag skips raw packet loads directly to four
varying `global_load_b128` activation instructions. Its later runtime branch
skips weight codebook/sign/decode/eight `ds_store_b128` weight publications
directly to four activation `ds_store_b128` instructions. Both arms enter the
same ascending four-K16 inner loop, containing16 static WMMA encodings, with
the two original stage barriers retained. Exact assembly line windows and
opcode counts are in [compile-gate.json](compile-gate.json); these are static
encodings, not cycle fractions. Compile/link exited0 before root authorized GPU
execution. The JSON's `GPU_executed:false` records that earlier gate's scope.

The [normal-exit log](gdb.log) establishes:

- All188,743,680 expanded BF16 gate/up words match independent CPU canonical
  IQ2 row decoding and repeat exactly at K64 offsets.
- Full2,359,296-element outputs match bitwise for runtime arm0 versus original
  IQ2, arm0 versus independently expanded-BF16 GU, arm1 versus arm0 and arm1
  versus expanded-BF16 GU. Every output is finite and nonzero; sumsq114.9722685.
- 41,359,577 activation words differ from their first64-position counterpart.
- All gate/up weights, activations and four routing-metadata buffers retain
  exact bytes after execution; their seven FNV1a64 receipts are logged.

The literal `no_GPU_result_before_run1` in one CHECK line is inherited stale
metadata text, not execution status. The actual resource/output/immutable
receipts and normal inferior exit prove this run executed. No source or binary
was modified after the run to conceal that label.

## Timing scope and limits

[Analysis](analysis.json) preserves all16 samples: eight per arm, each the
median of five HIP-event measurements after a warm call. Four windows alternate
ABBA and BAAB. Arm0 range2.841160–2.960441ms; arm1 range2.005441–2.103320ms.
Each window's ratio uses its two arm sample means; the1.43486x headline uses
the two overall medians. These are one-run observations, not confidence bounds.

Eight synthetic experts with128 routes each give144 CTAs and48.318GF useful
GU work. This is not the real full roster or a whole packed-FFN timing. Power
mode was not changed; per-arm clock/power measurements were not collected.
Runtime branching and compiler scheduling/lifetimes remain confounds even
though static allocation and the kernel entrypoint are identical. This bypass
jointly removes weight loads, lookup, arithmetic and LDS publication; its
latency difference cannot be partitioned into those components, called pure
codec time, converted into a physical issue ceiling or multiplied into the
untraced914.457-second serving budget. Prior negative transformation controls
remain valid. No production candidate, new sweep or1000TPS claim follows.

Immutable raw artifacts, executable, device code object, exact assembly,
source, fixture and frozen DSOs remain under
`~/.cache/ds41-runs/iq2-weight-reuse-runtime-v2`; hashes are in the compile gate.
[Plan](plan.json) retains the actual compile/link commands. Both compilation
and the separately authorized run used the shared GPU lock. The generator
itself never executes a GPU program; its `--compile` action only builds/links.
