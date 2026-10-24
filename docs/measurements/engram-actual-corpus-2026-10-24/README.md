# Exact captured Engram corpus and I/O screen

The actual fixed-q3 B2 diagnostic stream supplies exact tokens, including wrong proposals: request2cold and3continued in `decode17-q3-seed-block2-confidence-capture-v1`. Committed history comes from accepted token traces, proposals from the independently reproduced1K head chains. No retokenization or future tokens enter the history. Max-ngram4 needs three prior committed IDs; skip the first cold and first two continued cases whose true prompt tail is unavailable. Terminal rounds were already censored. This yields50cold+23continued cohorts.

`tools/diagnostics/prepare_engram_corpus.py` reads only GGUF header hash constants/token-map and computes every proposed cohort's row IDs. `tests/runtime/screen_engram_corpus.cpp` independently calls the existing native `DeepSeek4EngramHasher` and verifies all10512row IDs exactly, then reads their actual embedded264-byte rows through the existing registered `ReadOnlyFile::read_batch` path. Serial versus combined two-table batches both match a separate pread raw-byte oracle in every sample. Stage seed has one token/table; late has two/table. Depth256 scratch is exactly `BatchReadScratch::required_bytes(256)=2109440` bytes, unchanged by combining <=96requests. Standalone scratch is registered via the same implementation; it is not an engine budget-cap change.

Decoded raw-row LRU, **empty at decode**, after existing per-table/batch dedup:

|Phase|4096row hits|Late-only hits|16384row hits|
|---|---:|---:|---:|
|Cold|96/7200 (1.33%)|64/4800 (1.33%)|112/7200 (1.56%)|
|Continued|0/3312|0/2208|0/3312|

Cold ngram2 hit3.33%,ngram3 .67%,ngram4zero for4096rows. This rules out a useful decode-only row cache on this cohort. It does **not** estimate a cache populated by the true prefill stream; the old retokenized-prefix30%hit claim is a different workload, not validated here.

Mean actual row I/O, microseconds (ABBA-style alternating order per cohort):

|Cohort/stage|Warm serial|Warm combined|Advisory-cold serial|Advisory-cold combined|
|---|---:|---:|---:|---:|
|Cold seed|17.1|16.3|1371.9|1111.8|
|Cold late|43.0|40.3|2240.3|1961.4|
|Continued seed|12.5|12.6|1185.4|996.8|
|Continued late|25.3|26.6|1936.0|1757.5|

All warm samples read zero disk bytes. All targeted-advisory-cold samples show positive `/proc/self/io read_bytes`, and serial/combined totals are identical. Cold late serial p95=3532us,max3798us; combined p95=3101us,max4151us. This confirms only~.28mslate improvement from combining tables, insufficient for a new implementation (the prior synthetic screen was already rejected). Native decode also hashes/decodes rows and schedules its worker; these I/O timings do not measure that whole worker or exposed wait.

Actual cold seed+late serial sum3.612ms closely matches the newer normal run READ3.725ms/round, while warm sum.060ms shows that OS cache residency can plausibly explain the older READ.755ms. The normal logs contain **no per-batch distribution or cache-hit/read-byte counters**, so this is a supported hypothesis, not attribution. The admitted scratch path bypasses the legacy `TRACE_IO` site, which also only prints batches>=256rows. `DECODE_READERS` controls the unadmitted fallback, not this serialized scratch path. Both runs had94proposed lanes, and the newer run fewer seed rounds, so a5×READ increase is not explained by more logical rows.

Artifacts outside git: `~/.cache/ds41-runs/engram-actual-captured-corpus/{corpus.json,summary.json,warm.csv,cold.csv,*.stderr,io-analysis.json}`. Hashes retained alongside this report. The entire native compile+I/O experiment held the shared GPU flock, exited0, and released it; no GPU or model body was loaded. Source supports explicit request selectors; no production changes.

Reproduce preparation with `prepare_engram_corpus.py --capture-run RUN --model MODEL --output OUT`, using the saved `{phase}-head-replay.jsonl`. Build the standalone C++ fixture with runtime `deepseek4_engram.cpp`, `platform_io.cpp`, `platform_io_uring.cpp`, `-DLUCE_HAVE_LIBURING -ffunction-sections -fdata-sections -Wl,--gc-sections -luring -pthread` and runtime/nlohmann include paths. Run `screen OUT/corpus.json warm` and `cold` under the shared flock. Assertions must remain enabled.
