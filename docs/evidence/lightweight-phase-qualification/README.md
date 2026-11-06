# Coherent lightweight phase-timing qualification

The main server, maintained stager and CPU accounting test built successfully
from31c025ca with32parallel jobs. CTest passes. The fixed owner-thread record is
216B, included by the existing `control_payload_bytes()` sizeof accounting.
No GPU fences, callbacks or per-kernel trace workers were added.

The maintained actual coordinator fixture passes under GDB normal exit:
four distinct requests,2048+2048+6 bands, ratio2/hot3, native/compact authority,
serial-state comparison, caches/features/HC/private journals, cancellation,
reset/rebegin and physical owner refunds. Its entire179,138,344B state dump
matches the prior binary, SHA256
`32a1fda9f83e6633cae6f15a86baa46d01b3357ec960ae260f0c6bc39da8bd50`.
All complete and partial-cancelled timing reports have `accounting_valid=1`.
The canonical phase physical highwater/cap remains2,617,640,576B.

Reports use steady-clock CPU wall at existing synchronous boundaries. They
measure macro execution phases, not GPU busy or a per-kernel time partition.
Engram not-ready yields are counts, not disk-wait duration. Nested phase and
lifecycle scopes must not be summed together. No new serving TPS is claimed.

The actual-weight HC Lt path is present but default-off. The unqualified
split-only HC optimization remains in a separate worktree and is absent from
this build. Full build/stager logs and the large state dump remain under
`/home/llm-server/ds41-benchmarks/prefill1000/lightweight-phase-main-build-v1`.
