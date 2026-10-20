# Official released checkpoint versus native adaptive baseline

The completed reference export and native screen each passed **10 of12** short nonthinking structured tasks. Parsed JSON answers agree on **11 of12**. Both fail decimal_invoice and truth_table. On invoice, the reference returns45 and native29; the correct total is46. Both return satisfiable=true for the unsatisfiable truth-table case.

This provides no observed task-score regression on this small screen, despite the earlier measured token-distribution changes. It does not establish broad quality parity, long-context quality, or adaptive-candidate approval. Native hot expert residency may vary; detailed launch identity and update counters are retained with its report.

The reference uses official released FP4/FP8/BF16 values through TargetRuntime reference math without additional expert quantization. It is not an unavailable all-BF16 model or an independent hosted oracle. Native and reference prompt rendering/token IDs were separately audited across all12 cases. Reference timings are not performance benchmarks.

Evidence: records/official-native-practical-comparison-20261020.json binds both complete reports by SHA256 and lists every answer and verdict. records/official-practical-answers-1017/ retains per-case prompt IDs, runtime source hashes and sampled outputs. records/official-practical-answers-1017-execution.json records terminal success. The exporter completed with exit0; no native server was running concurrently.
