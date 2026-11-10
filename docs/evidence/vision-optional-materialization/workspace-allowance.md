# Current allowance: 3 GiB, with enforced component bounds

The initial additive 4 GiB proposal below was deliberately conservative. Real
HTTP testing showed that this profile could exceed the full expert-baseline
headroom: four correct image responses took 27.5–117.0 seconds, and the retained
baseline counters reached 137 GB of demand-loaded payload. This is a rejected
performance configuration, not a vision performance claim.

The current GPU allowance is 3 GiB: at most 1 GiB for the fixed BF16 weight
buffer and at most 2 GiB for graph scratch plus retained Lt workspace. The loader
checks predicted and actual weight allocation sizes; execution checks predicted
and materialized arena sizes. The rotary temporary runs after patch-arena
retirement and before transformer graphs. The existing kernel-pool/platform
allowances remain intact, and there is no model/encoder phase-overlap credit.
CPU patches, encoded rows and graph metadata are ordinary bounded host staging,
protected by the existing 8 GiB host guard rather than claimed as GPU tickets.
Startup producer and coverage consumer share one constant in
`common/vision_workspace_policy.h`.

The original proposal and its producer-wiring validation follow for provenance.

# Initial additive vision allowance in the mandatory bank

Complete startup execution producers now add 4 GiB when their authenticated
model descriptors include image router biases. `vision_workspace_bytes` reports
that addition separately from graph/kernel and opaque owners. This is summed
with the existing execution floor; no encoder/prefill phase-overlap credit is
claimed. MTP cohort producers inherit the ordinary MTP addition exactly once;
complete AR and prefill-cohort AR producers add the same allowance directly.

The loader and physical readmission copy the selected producer's allowance to
`admitted_vision_workspace_bytes`. Incomplete/kernel-only plans cannot authorize
same-bank lazy encoder loading. Consumers must check this field before omitting
the separate transient vision reservation or granting image workspace coverage.

The actual vision weight buffer and encoder scratch already acquire mandatory
bank GraphBuffer tickets. Weights remain charged until unload; scratch is charged
until arena retirement. The 4 GiB addition creates capacity for these owners and
bounded staging alongside existing execution owners, rather than treating the
physical admission check as new capacity or charging resident weights twice.

Validation: CPU allowance test confirms text plans are unchanged, the exact
additive amount, inheritance without phase credit, duplicate charge rejection and
overflow rejection. Producer, loader and backend translation units pass private
syntax checks with the current HIP build flags. The backend emits an existing
unrelated indentation warning in fixed_signature_resource.h. No GPU execution,
model load or main build mutation was performed.
