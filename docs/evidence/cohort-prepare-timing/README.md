# Cohort prepare subphase telemetry qualification

Source changes are d4c9d7b0. Isolated compile session32990 exited0: only the
changed host stager translation unit and maintained stager fixture were
compiled. The copied common archive replaces its stager member. Root archives,
objects and all4GGML libraries retain their pinned hashes. The private fixture
includes the current graph implementation rather than reusing a stale graph
object. A private server was also relinked from unchanged server objects plus
the modified copied common; no root build artifact was overwritten.

Artifact: `~/.cache/ds41-runs/cohort-prepare-timing-v1`.
`compile-gate.json` and `server-link-gate.json` record pins/commands.
`qualification-plan.json` prepares baselineOFF/candidateOFF/candidateON with
the same private fixture and actual production selector DSO copied into a
separate private runtime. Per-arm ldd confirms all four GGML libraries resolve
inside the intended private directory. This plan has not yet run GPU.

The existing fixture covers synthetic active mixed authority, ratio2/hot3,
four2048+2048+6 streams, full canonical state, journals, cancellation and restart.
It is neither full-model quality nor production admission. The source gate
explains nested versus top-level wall fields and the absence of new GPU syncs.
