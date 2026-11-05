# Four-stream PAD8 engine screen

Four fresh 16384-token prompts completed in **160.333286 seconds / 408.748560 aggregate TPS**. Native logs confirm one four-member cohort with 1024 rows per member. Capacity remains 401408 with four slots, balanced hardware mode, unchanged numerical policy and MTP off. Cached tokens, process swap and expert demand-I/O waits were zero. Controller and launcher exited normally.

This is an unprofiled short engine measurement, **not four-by-128K qualification**. The earlier 347.276 TPS run was instrumented with kernel and HIP tracing; differences also include adaptive expert residency. Therefore the ratio is not a controlled padding speedup. The separate extracted-kernel PAD0/PAD8 test establishes the bitwise-equal 1.234–1.238× attention-kernel improvement.

At this short measured rate the remaining aggregate-rate ratio is 1600/408.748560 = **3.914×**; this does not forecast long-context performance. The next experiments are the qualified two-pass attention operator and a larger existing 2048-row configuration, subject to unchanged admission gates.
