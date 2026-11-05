# Activation delivery repair: compile-only failed gates

The qualified SSA weight-prefetch trace identified four serialized activation loads. These private controls hoist source IDs and batch four raw `uint4` BF16 loads after weight decoding, preserving the original geometry and arithmetic. None passed the zero-scratch gate; none ran on GPU.

| Version | VGPR | Private bytes | Spill words |
|---|---:|---:|---:|
| Hoisted 64-bit activation addresses | 256 | 16 | 3 |
| Post-weight scheduler fence | 256 | 40 | 9 |
| Bounded u32 activation offsets | 256 | 28 | 6 |

The u32 version achieves the intended address lowering: four independent 32-bit offsets plus uniform scalar base `s[28:29]`, with all four global loads at `0x95914..0x9592c` before the first consuming LDS store `0x95984`, after the final weight LDS store `0x958ec`. Four persistent offsets replace four 64-bit activation pointer pairs. Nonetheless, three quantweight row pointer pairs spill across the loop (six scratch stores and six loads); this is actual ISA scratch, not just metadata. No latency or quality result exists for these versions.

The bounded-u32 contract requires source IDs below8192 and K5120: byte offsets remain below84MiB. The fixture validates its stricter source-ID bound128. Invalid rows read a safe live row and are zero-masked after the batched loads. This is a private bounded fixture, not general production support. No register clamps or resource metadata changes were used.

`gate.json` records immutable artifact paths and codeobject hashes; `u32-resources.txt` preserves actual compiler metadata. The build completed normally; the resource gate is the reason execution stopped.
