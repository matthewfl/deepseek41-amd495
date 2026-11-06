# Four-stream 128K ring-span confirmation — in progress

The immutable runtime built at fc6782f0 adds the qualified two-span raw-ring publication to the prior fused64 configuration. Four fresh131072-token prompts,2048 member rows,401408 capacity, exact indexer, activation precision and balanced power policy remain unchanged. No expert/selection payload readback is enabled. The source default commit1b330306 selects the same path, while this frozen build enables it explicitly through LUCE_DS41_RAW_RING_TAIL_SPANS=1.

Build81405 exited0. Launcher46906, controller3408 and read-only sampler58285 were started. Native461855 was authenticated by its immutable executable path. **No throughput result yet.** Live artifacts and server log are at `/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1`. Poll process/session state before deciding this run is terminal; absence of a result file is not a reason to restart.

Compare final full-run kernel counts, copy/conversion time, outside-kernel interval and wall time with the prior464.515TPS profile. The isolated32x tail-graph improvement does not predict a32x server speedup. [Actual stager and admission qualification](../raw-ring-stager-qualification/README.md) passed byte-exact state and unchanged producer bounds before this launch.
