# Completed four-stream 16K CPU/HIP attribution run

Native, launcher and controller exit normally. Four fresh 16384-token prompts formed the intended four-member / 2048-row cohort. Total65536 fresh tokens, no cache hits,171.510s shared prefill wall,382.112 aggregate tokens/s. This is an instrumented 16K attribution measurement, **not 4×128K qualification, a matched baseline comparison or an end-to-end speedup claim**.

Runtime freezes the integrated native FP4 packet loader and prefill-only indexer key reuse policy. CPU sampling was paused during initialization and toggled around requests using the authenticated native PID. SDK kernel/HIP/marker traces and signal CPU experiments are finalized in `/home/llm-server/ds41-benchmarks/prefill1000/four16k-cpu-hip-profile-v1`. Analysis of these traces follows separately; no restart is required. Descriptor limit524288, unlimited memlock, unchanged balanced power and8GiB host reserve. Observed native VmSwap remained0.
