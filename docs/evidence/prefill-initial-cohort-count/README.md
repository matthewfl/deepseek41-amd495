# Initial one-to-three-member coordinator qualification

Fresh paired server/supporting archive and actual stager fixture build passed.
The CPU generation/admission test passed counts1–4, unused slots, duplicate
identities, unequal/context/checkpoint rejection and asynchronous generation
retirement. Three small actual-runtime tests then passed under gdb and the
exclusive GPU lock:

| Initial members | Case | Member rows | Wall seconds |
|---|---|---:|---:|
|1|Mixed compact/native experts|2048|17.32|
|2|Causal/KV-only intervals|512|2.67|
|3|Real asynchronous Engram fixture|512|5.44|

Each checks independent serial cache/history/compressor/features and per-band
journals, global/native counters, absent-member allocation, cancellation and
retirement. The singleton verifies immediate retirement after cancellation;
the other cases compare survivors. All debugger exits were normal. This
qualifies the tested coordinator cases, not full-model TPS. Dedicated actual
MXFP8 shared-projection numerical and complete descriptor-memory proofs remain
separate gates before a full-model run. The runtime also includes the packed
shared-FFN branch; the detailed equality/tolerance checks are in retained logs.
