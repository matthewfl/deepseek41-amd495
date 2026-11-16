# Projection-only SMALL IQ2 GU ATT preparation

No GPU run has been performed. The current server benchmark owns the device.

`extract_module.py` copies the existing MMB device ELF directly from the current
HIP library's `.hip_fatbin`, records its exact byte offset and hashes, and picks
the production DS4 SMALL IQ2 GU symbol. It does not compile device code. The
host calls that unchanged symbol with its exact seventeen-argument ABI.

The fixture reconstructs the existing controlled 4096-row weighted marginals:
223 active SMALL IQ2 experts / 5271 routes; all 259 SMALL descriptors across
formats remain in their original scan order, with the rest of the 769 descriptor
capacity sentinel-filled. The production grid remains 36×769 with 256 threads.
Only the 223 applicable gate/up weight pairs are allocated, each independent.
Weights are legal synthetic finite IQ2 encodings, not the original fixture's
quantized bytes or captured model payloads. Activations are varying BF16.

Exact payload is 1,356,410,880 bytes. Explicit device allocation upper budget is
1,738,304,392 bytes including input, full routed BF16 output, F32-store reference
and metadata/guards. Host staging is under 100 MiB. HIP/module opaque overhead
has not been measured. Before allocation the host requires MemAvailable to
exceed explicit device bytes plus an 8 GiB guard; root must also check actual
quiesced-server headroom immediately before authorization. No persistent owner
or serving memory policy changes.

Launches one/two check all active outputs against the same production kernel's
F32 store rounded to BF16; 64 independent canonical decode→BF16, FP64 dot/SwiGLU
spots include last output columns and tail routes. Thresholds are NMSE<1e-4,
maxabs<0.01. Wrong-format/sentinel destinations stay poisoned. Third launch is
the ATT target and is followed by fresh full-output, guard and immutable checks.
It has no GGML graph parent; only exact kernel/module/ordinal/grid identity is
claimed. No performance timing or full-FFN accuracy claim is made.

Prepared binary, extracted module, pins and exact profiling argv reside under
`state/qualification/prefill-fp4-20261115/small-iq2-att-projection/`. The profiling
plan uses retained SDK7.14's working gfx1151 decoder, CU1/SIMD0, SE mask1, 64 MiB,
third exact matching kernel and a bounded GDB child. Overflow or decode warnings
must fail closed; do not silently retry or sparsify the grid.
