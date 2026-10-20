# First native-value MTP execution

2026-10-20, native source a2870ef. This is a successful short-context functional test, not a64K throughput qualification or a speculative speed win.

The preserved engine loaded all79 tensors of the value-preserving official DSpark artifact. Weight payload7.913GiB plus the pinned journal/metadata and64MiB rollback arena totaled8,566,194,176 bytes (7.977890GiB), within its existing8GiB promise. The runtime then changed future MTP reservation to0, so resident weights were not also counted as future storage. No additionally quantized draft checkpoint was substituted.

Two standard /v1/chat/completions requests completed with spec_decode_ran=true. The first generated “The capital of France is **Paris**.” in9 tokens: acceptance1.0, prefill1130.3ms, decode767.0ms, strict8-forward rate10.43TPS. The second generated32 tokens of a sensible Python addition function: acceptance0.645161, prefill919.4ms, decode4301.3ms, strict31-forward rate7.207TPS. The native report attributes most time to sequential verification and accepted-prefix application. These tiny prompts include fixed setup costs and are not comparable to64K500TPS prefill.

Reference-exact verification still runs q1 serially. MTP is therefore functional but has not demonstrated an improvement over ordinary decoding. Whole-decode owner freezing currently suppresses routing/calibration samples, which is explicitly temporary; commit-aware per-transaction sampling is being implemented. The server's step counter remained0 under that freeze. This must not be presented as completed MTP adaptation.

The independent16GiB available-memory guard observed minimum20.396GiB and sent no signals. Process VmSwap was sampled0 after draft load. The owner intentionally sentSIGTERM after both requests; GDB recorded normal exit0, and all test/watchdog handles were reaped. The immutable binary/libraries and hashes remain under ~/ds41-lucebox-serving/adaptive/build-mtp-a2870ef.

Initial HTTP client attempts used unsupported /v1/completions and failed404 before inference. The corrected client discovers the advertised model ID and uses /v1/chat/completions; these failures are retained as evidence and are not counted as model tests.

Evidence: records/native-mtp-a2870ef-results.json, chat.json, complete server.log, guard.json. Remaining work includes commit-aware samples, full-model speculative/AR quality comparisons, long-context snapshot phase qualification, and integrated64K speed.
