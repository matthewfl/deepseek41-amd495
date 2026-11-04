# Synchronized 2048-row cohort: first full-model short measurement

Four fresh 16,384-token prompts completed in **187.654969777 seconds**, or
**349.236687 aggregate tokens/s**. All four requests were active and cached
prompt tokens were zero. The shared clock includes queueing and ends at the
last first token. This is a short-context measurement, not the 128K goal.
The 1,600 TPS target needs another **4.58x** at this context alone.

Capacity stayed 401408 with four slots; balanced chassis mode was unchanged.
MTP was omitted for this prefill-only run, matching the prior short profile.
The active native/compact expert policy remained enabled. A frozen executable
and libraries (snapshot receipt) ran under GDB without SDK profiling. Exact
prompt construction adds a distinct diagnostic tag to the existing diverse
corpora. Do not interpret comparison against either the earlier profiled16K
control or the full128K baseline as a controlled end-to-end speedup.

Physical readmission passed after the full resident baseline loaded. Formation
logs confirm four synchronized2048-row members. Repeated pinned graph buffer
allocation messages motivate investigating generation-owned scratch reuse;
counts do not prove how much wall time allocation consumes.

Optional CPU perf attachment failed before any further request, for both
hardware cycles and software CPU-clock sampling. The successful descendant
software-event probe suggests checking launch-under-perf next rather than
requesting system-wide permissions. No CPU profile was obtained. The server
then shut down normally to release memory for small kernel tests.
