# KV-only metadata pruning: current-source check

The maintained CPU metadata target was rebuilt against current sources and ran
under GDB with child exit propagation: exit 0, nine cases, normal inferior exit.
Assertions are enabled (`-UNDEBUG` follows `-DNDEBUG`). No model weights or GPU
inference were loaded. The full test output and source/binary hashes are retained.

Cases cover compression ratios 1, 2 and 128, small physical graph oracles and
8192-row metadata graphs. For ratio 1 without Engram, the existing assertions
explicitly verify zero FFN arena/nodes/scratch and fewer attention graph nodes
in KV-only mode. This is a graph construction/metadata check, not a GPU execution
trace or a performance measurement. Source review separately confirms that the
coordinator suppresses FFN execution at KV-only boundaries and graph expansion
deduplicates tensor identities. There is no evidence here of a removable second
FFN execution in the preparation span.

The first attempt used a stale October executable with current shared libraries
and aborted on an expert-count assertion. Its external log remains in
`~/.cache/ds41-runs/kv-only-metadata-audit-v1/`; that failure is not a serving
failure and is not used as pruning evidence. The subsequent targeted build also
rebuilt the HIP MMB dependency, so the resulting local build must not be described
as byte-identical to the frozen full-model benchmark binary without new hashes.

Reproduce from a configured build:

```sh
cmake --build build/server --parallel 32 --target ds41-prefill-metadata-sizing
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 gdb --batch --return-child-result \
  -ex run --args build/server/ds41-prefill-metadata-sizing
```
