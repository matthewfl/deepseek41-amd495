# Four-row BF16-table layout: traffic improves, complete FFN does not

This model-free experiment uses the captured layer-8 routes and inputs with source-consistent epoch-0 baseline weights. It is not a replay authenticated by capture-time weight hashes. The candidate changes only the addresses of the lossless BF16 magnitude-table representation: four weight rows share each K64 stripe. Activation precision and original cold-expert fallback remain unchanged. All 1,132,462,080 hot weight words, inverse packed codes/tables, hidden outputs and routed final outputs pass bitwise checks under GDB (exit 0).

| Matched warm measurement | Original | Candidate |
|---|---:|---:|
| Complete gate/up, including descriptors and pack | 139.043 ms | 142.227 ms |
| Complete FFN | 225.222 ms | 230.559 ms |

The separately measured pack takes 9.415 ms. It is included in candidate measurements; subtracting it does not establish an independently measured persistent-pack result. The transient packed owner is 849,346,560 bytes, while original weights remain resident.

GCEA read requests for the hot candidate fall from 20.999 GB in the preceding row-major experiment to 6.379 GB with stripes. These are requested bytes, not physical DDR bytes. Complete matched gate/up requests are 13.221 GB read / 0.266 GB write for original versus 12.924 GB / 1.092 GB for candidate, including repacking and fallback. Instrumented stage times are 161.165 versus 166.300 ms; use the warm table above for the performance conclusion. SARB stall ratios are separately collected and do not establish bandwidth saturation.

The candidate uses 256 VGPRs, 55,296 bytes LDS and no private storage or spills. Coalescing fixes the measured request amplification, but this version is not an FFN improvement and is not integrated into serving. The next discriminator is matched instruction tracing of premature packet waits, rather than another speculative layout change.

Receipts in this directory retain the source/build plan, resource/ISA gates, complete GDB log, raw counter CSVs and machine-readable summary. Full-system throughput remains 401.849 TPS; this experiment does not provide a new four-stream HTTP result.
