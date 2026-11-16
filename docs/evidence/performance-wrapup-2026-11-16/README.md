# Performance wrap-up evidence

See [the report](../../performance-wrapup-2026-11-16.md) for interpretation. `manifest.json` lists the compact receipts. Each scenario file preserves benchmark timings, the conservative native fraction, concentration statistics and the SHA-256/path of its complete local result. Large prompts and per-expert rosters remain in the referenced local state directory rather than being duplicated here.

`binary.json` identifies the measured server binary; the later spare-page admission patch is separately CPU-tested and is not part of that binary. `scenario-summary.json` contains derived routed-FFN arithmetic rates and read-only hardware observations, with units and interval scope. `old506-current317-comparison.json` and `prefill-operation-traffic-accounting.json` preserve the source accounting and historical comparison.

Counters describe committed nonzero full-profile expert selections. Non-native combines IQ1 and IQ2/Q2; it is not a measured all-2-bit fraction. The `passed` fields preserve the former >500 TPS and >50% native gates, not HTTP correctness status. Whole-request arithmetic rates are partial logical FFN work, not total issued device operations. GPU read-request counters in the report are not validated physical DDR traffic.
