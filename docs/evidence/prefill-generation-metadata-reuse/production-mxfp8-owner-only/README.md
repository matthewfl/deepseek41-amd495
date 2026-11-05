# Production-default metadata owner comparison: qualified scope

The metadata ownership change preserves all captured graph state byte for byte on the bounded synthetic fixtures. **Serial-versus-packed numerical qualification remains FAILED.** No threshold was changed. Both metadata-owner controls record every numerical failure and return exit 1 after completing lifecycle checks; the test driver returns success only for owner equivalence, not numerical quality.

The explicit synthetic codec variant converts the existing Q8 shared matrices with canonical GGML MXFP8 quantization, validates encoded rows and finite decoding, and reports conversion error. Both reference and cohort use those same immutable MXFP8 payloads. This is production codec/dispatch coverage, not real-model payload or model-quality qualification. Original Q8 fixture and earlier failures remain preserved.

All EXECUTOR_DEFAULTS are imported from the authoritative module. Explicit shared-arena/Flash and arena-chunk=0 select the actual intended reusable path. The two-layer mixed/Engram fixture disables causal-tail because it lacks late decoder-only layers; the four-layer causal fixture enables it. Environment receipts include these overrides.

| Fixture | Complete serialized bytes per owner | State SHA256 |
|---|---:|---|
| Initial2, causal/KV-only, 512+512+6 | 51,277,480 | 9db3e89d4018b5525624f1864e384ffe681a83f5e12da66c75118b92ef59e2c2 |
| Initial3, real Engram, 512+512+6 | 67,367,872 | d468f26cf1398e958f39be75d53578e6359b1e8f8288b2d8b179324eb541a10b |
| Initial4, registry-owned mixed4/16, 2048+2048+6 | 179,138,344 | fe64fc456ca5817b5de16e030a9adfac0d6c9156635a85601d02b9fffbbd0b63 |

Each dump includes every serial reference, every completed cohort member, and every cancelled-cohort survivor: canonical cache/compressor arrays, counters, Engram history and target features. Per-request journals, active native counters, tentative-publication exclusion, cancellation, ordinary-mode exclusion and foreground/async-child retirement checks remain fatal and passed. Normal GDB exits were code01 from the preserved final numerical verdict, with no signal. Exact112MiB syscall counts were measured in separate direct runs, not under GDB.

Direct mappings/locks/unmaps decreased **37→10**, with peak one owner and zero remaining owners. Serial references account for eight unchanged mappings; normal cohort and cancelled cohort each allocate one reusable owner. The change removes27 mapping/locking/zeroing cycles (3024MiB cumulative volume); it does not lower the peak floor or establish throughput. Minor faults were144143 versus138999, observational only.

Initial strict tests failed before cancellation: causal state5 NMSE2.32333856e-6/maxabs0.0263671875, Engram state5 NMSE6.58146288e-8/maxabs0.00415039062, mixed state5 NMSE2.49098403e-6/maxabs0.0244140625. The owner comparison deferred these identical quality failures until cleanup without relaxing them. The cause is not qualified by this experiment; width-dependent shared-projection arithmetic remains a candidate.

After building the server and stager fixture targets, reproduce under the exclusive GPU lease. The driver copies the archive and replaces its stager object in the private output directory:

```sh
python3 bench/metadata_reuse/qualify.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/prefill-generation-metadata-reuse-mxfp8 --build-only --mxfp8 --skip-singleton
flock -w 180 /home/llm-server/.cache/ds41-gpu.lock python3 bench/metadata_reuse/owner_only.py --output /home/llm-server/.cache/ds41-runs/prefill-generation-metadata-reuse-mxfp8
```

The generation metadata owner was integrated as `00f6123`; the fixture-only selector compiles out of the server. The copied archive and test binary remain private. Admission floors and numerical policy are unchanged. The ownership results do not establish a throughput gain or turn the pre-existing serial quality failures into passes.

The integrated main server, stager fixture and reusable-metadata unit were rebuilt
successfully (`659825f`, subsequent `f5e298b` changes documentation only). The
CPU ownership unit and the full owner-only matrix were rerun against rebuilt
main libraries. All complete dump hashes match the private experiment above;
mapping/lifecycle assertions passed, and serial numerical failures remain
unchanged. See `main-integration-results.json`; raw rerun logs are in
`~/.cache/ds41-runs/main-metadata-owner-integration`. No full-model throughput
claim follows from this integration test.
