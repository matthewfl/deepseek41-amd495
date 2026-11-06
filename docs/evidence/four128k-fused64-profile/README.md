# Full four-stream fused attention confirmation

Run artifact: `/home/llm-server/ds41-benchmarks/prefill1000/four128k-fused64-marker-profile-v1`. Launcher session46334 and controller68039 started after production build44971 and owner-sizing build91505/test all exited0. At this checkpoint initialization is live; no throughput result or goal completion is claimed.

The frozen runtime incorporates the default-off fused64 attention path frombc393863. This run enables only `GGML_CUDA_DS41_PREFILL_FUSED64=1`; the original configuration, four fresh131072-token prompts,2048member rows,401408capacity, precision/adaptive expert policy and balanced power remain unchanged. Kernel+marker instrumentation matches the production profile reference. Diagnostic payload dumps are disabled. Full build/source/config/library hashes are retained in receipts. The controller validates actual four-member formation and2048 execution and stops the authenticated native process on completion.

Actual backend fixtures independently qualified the path at1024/2048rows and128K context, both query layouts, partial and invalid selections, forward/inverse RoPE, full outputs/FP64 spots and owned graph replays. Whole-operation speedup is1.51–1.53× in those fixtures; this is not the server gain. Current authoritative completed full-system baseline remains450.375TPS. The1000TPS goal remains active.
