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

## Completed combined qualification

The authorized baseline-only session87056 and remaining-arms session81801
both exited0; all three GDB inferiors exited normally. BaselineOFF,
production-selector candidateOFF and candidateON produce identical full-state
dumps: 179,138,344 bytes, SHA256
`32a1fda9f83e6633cae6f15a86baa46d01b3357ec960ae260f0c6bc39da8bd50`.
All input/owner/journal/cancellation/restart checks pass; private and baseline
pins are unchanged. No GPU profiling or full model was used.

TimingOFF emits no cohort wall or prepare summaries. TimingON emits one
complete cohort (24 prepare calls), one empty partial-reset cohort (0), and
one partial-cancelled cohort (19). Every macro wall record has exactly three
prepare groups; their calls sum to macro calls, all nested engine accounting
checks pass, and status is preserved. Outer prepare group wall closes within
40 microseconds for the complete cohort (1123.205 versus1123.165ms), and within
32 microseconds for the cancelled one (901.735 versus901.703ms). These small
boundary differences include extra timer/ROCTX scope overhead; they are not
new GPU service. The actual projection/indexer/attention graph-compute field
is populated (914.607ms complete cohort), proving counters reach the maintained
stager rather than only an unused monolithic path.

The fixture did not execute KV-only or zero-completed-graph prepare calls;
those groups are compiled/source-wired but not dynamically qualified here.
It did exercise partial reset/cancellation, full2048 and tail6 calls. This
qualification establishes numerical transparency and reporting closure; its
8-second process wall differences are not a performance benchmark. It does
not authorize a full128K run. The isolated server and current source remain
available for the parent's next explicitly selected run.
