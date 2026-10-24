# Six-slot replay normal qualification

The joint goal remains unmet: cold prefill **514.010262 TPS**, cold sustained decode **16.182467 TPS** (127/7.848 s), continued **16.450804 TPS** (63/3.8296 s). Functionality passed, headline eligible, GDB0. No defaults should be promoted from this result.

Run `decode17-b3-qcap4-replay6-normal-v1` changes replay capacity4→6 only relative to the B3/qcap4 launch arguments (apart from output path). Strict ratio1/exact target verification, native B3 proposals, paired adaptive/confidence, normal publication, all resource quotas and power policy remain unchanged. No SDK/perf/capture instrumentation. Four executable/library hashes still match. Startup/final observations report balanced OS policy, powersave governor and balance_performance EPP; chassis mode is unknown and untouched.

Actual peak occupancy reached6 executables,29121 aggregate HIP nodes, largest5763 and3367033 signature bytes. Limits remain32768 aggregate/8192 per executable/8MiB signatures/16MiB metadata/dedicated256MiB replay opaque plus untouched ordinary1GiB. Accepted-node limits do not prove an arbitrary transient capture bound. The controlled fixture, not these terminal signature counters, supplies pinned metadata bounds.

The cold snapshot has zero executable LRU evictions versus three in the four-slot predecessor; this proves that the cold cache-fit mechanism operated, not a causal throughput gain.

Totals14 captures,65 replays,32 warmups and zero fallbacks. Terminal executable LRU evictions remain9, the same count as the four-slot predecessor; different widths, number of rounds and expert trajectories prevent claiming isolated cache benefit. Cold widths q2=36/q3=9/q4=15 and67/99 proposals accepted over60 rounds. Continued q1=1/q2=9/q3=8/q4=8 and37/49 accepted over26 rounds. B3/qcap4 actual forwards are recorded per request in JSON. Terminal cost estimates are learned EMAs, not independent per-width measurements.

Timed normal publication shows80 publications and68 hot versions; snapshot bytes are not a global physical high-water mark. Timed process swap0; final native VmSwap0. All baseline groups remain resident. Per-request cache snapshots retain intervening prefill work and are not decode-only counters. Cold READ/WAIT/full-set excluding WAIT are1.810783/.356817/1.621267 ms per round; continued5.034769/2.259769/1.805654. READ overlaps compute and must not be added to WAIT. The cold yield reduction and continued I/O/trajectory differences limit attribution.
