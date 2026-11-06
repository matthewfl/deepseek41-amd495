# Pipeline expert groups within one packed FFN

## Completed decision

The [complete-operation control and trace](../evidence/ffn-expert-parity/README.md)
passed numerical, intermediate-buffer, journal, immutability and ownership
checks. Original serial averaged280.256ms, partition serial286.931ms and
partition overlap288.000ms: overlap is2.76% slower than the original.
The candidate is not integrated into serving.

The same-binary trace confirms actual GU/down dispatch overlap. Median odd GU
grew74.930→115.467ms and even down42.067→65.333ms; their union barely changed
(116.914ms partition serial versus115.467ms overlap). Nonoverlapping even GU
and odd down remained close. Profiling drift prevents exact causal accounting,
and dispatch intervals do not prove CTA co-residency, but the result rules out
the simple assumption that resource-fit arithmetic makes this overlap free.
Root independently reproduced the retained25-packet analysis exactly from the
raw kernel CSV and driver log. No group-count/tile sweep or additional GPU run
is justified by this negative complete-operation result.

## Motivation and scope

The latest four-stream 128K prefill measured 573.333 aggregate tokens/s.
The lightweight wall profile assigns 386.477 seconds to packed FFN compute
out of 914.457 seconds. The older detailed trace assigns 182.924 seconds to
compact gate/up and 102.893 seconds to compact down. These are separate runs;
the older kernel times are not measurements of the newer run.

Test whether down projection for one expert group can overlap gate/up for
another group inside the existing 8192-row packed FFN. This preserves batching
across four streams, adaptive expert versions, activation precision and the
existing workspace. It is distinct from the completed negative FFN/attention
overlap test and from overlapping two complete FFN batches.

This is a bounded experimental gate, not an enabled serving optimization or
a forecast that 1000 TPS is attainable. With two balanced groups, perfect
overlap could hide at most roughly half the older compact-down duration
(51 seconds), before overhead and interference. Other substantial improvements
would still be needed.

## Dependency graph

Partition experts by even/odd ID without changing descriptors or routing.
On the main stream, run both BIG and SMALL gate/up for group A, then record
a precreated readiness event. A child stream waits on that event and runs
both BIG and SMALL down projections for A. Meanwhile, the main stream runs
both gate/up kernels for B. Keep the native expert chain serialized for the
initial control. Run B down on the main stream and join A before combination.
An earlier join before the native chain is acceptable for the initial control;
the tested schedule must be recorded explicitly.

Every route destination is `token * routes + route_index`, with exactly one
owning expert. Consequently A down reads only completed A hidden rows while
B gate/up writes separate B hidden rows. Group guards must precede pointer
access, missing-weight/NaN helper stores and format-dependent work, after
descriptor sentinel and expert-ID extraction. Reuse the original mathematical
helpers and leave descriptor arrays immutable.

The child completion dependency must precede combination, backend return,
workspace reuse, expert snapshot release and cancellation/error retirement.
No payload region may be borrowed merely because the original serial schedule
made it temporarily unused. Precreate streams and events outside capture;
captured execution must form one connected fork/join graph. An ordinary async
complete-operation control can establish value before capture integration.

## Why this overlap is worth one control

Current compact gate/up uses 55,296 bytes LDS and 253 logical VGPRs. Compact
down uses 36,864 bytes LDS. One GU plus two down workgroups requires 129,024
bytes LDS, below the 131,072-byte WGP limit by 2,048 bytes. Using conservative
allocated register classes of 264 for GU and 240 for down gives
`2*264 + 4*240 = 1488` words per lane across each SIMD, below 1536. Six wave32
contexts per SIMD are below the wave-count limit.

This is only necessary resource arithmetic. Down logical/compiler metadata
and SDK-reported register counts differ; record the exact new compiled
metadata rather than substituting one count for another. Physical SGPR
allocation, scheduler placement, cache competition and instruction issue can
still prevent useful overlap. Prior attention overlap had a different resource
combination and regressed through interference. No speedup is assumed here.

## Required experiment

Use the existing complete mixed-FFN fixture with four 2048-row members,
336 compact and 48 native experts, identical input, weights, routing and
workspace/version leases. This synthetic format mix is not the complete
production roster distribution.

Compare three paths in the same compiled artifact:

1. Original serial complete FFN.
2. Group-partitioned serial FFN, charging extra guards and dispatches.
3. Group-partitioned overlapping FFN, charging events and joins as well.

Verify complete outputs, journals/completion state, immutable inputs and
descriptors, balanced ownership and finite nonzero results. Record compiled
resources before timing. Time the whole operation in interleaved windows;
do not infer benefit by subtracting isolated GU/down durations. Serialize
build/GPU work with the shared flock and use at most 32 CPU threads.

If complete-operation timing shows a material repeatable improvement, collect
one short trace to confirm actual GU/down overlap and quantify interference.
Only then consider captured serving integration and a fresh four-stream 128K
qualification. If partition overhead or resource interference cancels the
benefit, retain the negative evidence and close this schedule without a tile
or group-count sweep.
