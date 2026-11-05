# Shared phase arena diagnostic, no admission

Private matched startup object plus graph-including fixture, current main GGML backend. No tensor payload allocation or numerical kernels. Source-only4096 extension is diagnostic-only and always returns incomplete; all production4096 guards remain closed. Configured capacity401408×4, bounded histories131072 and ordinary full-context512 fallback remain unchanged.

| Member rows | Shared SUM bound | Max actual arena* | Potential difference | Diagnostic conservative floor | Hypothetical peak floor |
|---|---:|---:|---:|---:|---:|
| 2048 |3,849,904,128 |2,617,647,104 |1,232,257,024 |14,501,074,944 |13,268,817,920 |
| 4096 |7,631,618,048 |5,238,865,920 |2,392,752,128 |20,063,696,896 |17,670,944,768 |

*Maximum of actual attention/packed/ordinary FFN arena and conservative Engram all-temporary bound; HC-pre/post stay independently charged. Attention includes the existing two independent maximal identity/concat selection charges. The2048 packed family exhausts8211 graph cases;4096 only43 endpoints (forty model bindings plus active counts1..3), so cannot qualify its full family.

2048 actual attention2,585,944,064 bytes; packed2,617,647,104; ordinary FFN553,802,240. Current packed all-temporaries2,954,981,376 differs from earlier3,332,468,736 because current graph composition changed. Reducing packed SUM alone would not lower the floor: attention dominates the old shared bound.

These numbers do not yet prove a safe production credit. Existing attention row-class proof bounds the sum of all tensors; GGML allocator highwater monotonicity does not follow automatically. Canonical singlechunk matching, per-invocation actual plan ceiling, family guards and real alternating phase/lifetime/numerical fixtures are required. No unconditional subtraction has been enabled.

The runtime allocator currently frees its whole vbuffer before growth. With one chunk this prevents accumulation of historical per-chunk maxima. Each owner is transferred serially across attention/Engram/packed phases with backend fences; HC-pre/post remain separate. The new policy must enforce the canonical constructor directly rather than assuming a mutable environment flag.

Driver77023 completed successfully and released the exclusive lock. The diagnostic driver source is `bench/diagnose_cohort_phase_arenas.py`; it uses explicit local private paths and copies/replaces only one startup object in a private archive plus one fixture TU. It is not a maintained production launcher.
