# Source-specific router audit and bounded prefill profiling

The actual IQ2/Q2 bootstrap GGUF is architecture `deepseek41`. Its metadata has
no hash_layer_count key and its tensor directory contains **zero tid2eid tables**.
The loader explicitly defaults V4.1 hash layers to0. Reading5,828,296 header bytes
confirmed this without loading or mapping expert weights. Therefore the proposed
offline token-hash route histogram is inapplicable: every expert router depends
on hidden states from the model forward. Do not substitute generic DS4 hash
routing or a uniform histogram as the measured route distribution.

Evidence: `records/ds41-hash-routing-prompt-audit.json` records source/header
hashes and counts; `experiments/audit_lucebox_hash_routes.py` reproduces the
CPU-only check. The frozen source-review prompt has65,536 raw user tokens with
the official tokenizer. A minimal source-renderer nonthinking wrapper produces
65,540 official-tokenizer tokens, while the actual HTTP server reported65,553.
Those CPU tokenizations do not establish exact server-template/tokenizer parity.
`bench_http.py --prompt-file` reads this same text unchanged and submits a single
user message. Server usage remains authoritative.

The existing ROCTX instrumentation needs no new engine code. `LUCE_DS4_ROCTX=1`
emits `ds4.layer_range` with mode, token count, layer_begin/end and device. In the
monolithic layer-major path these scopes identify individual layers and bands.
Use HIP API correlation IDs to associate asynchronous dispatches with scopes;
do not simply select kernels whose execution timestamps fall inside a host span.
The normal phase telemetry is additive coarse timing; a kernel trace gives the
MMQ kernels' actual durations. Keep diagnostic traces separate from headline TPS.

## Exact existing-tool command, manual launch

Run this only after the chosen binary passes correctness and is frozen. The
baseline below uses the existing mixed bootstrap configuration without native
promotions. Change the explicit binary path only to a newly qualified immutable
candidate. The launcher itself holds suite.lock; **do not take a second flock
around this command**. No service or automatic startup is involved.

Terminal1, from `/home/llm-server/ds41-adaptive-runtime`:

```sh
(
profile_rocm=/home/llm-server/llm-lab/builds/rocprofiler-local/opt/rocm
profile_output="$PWD/records/lucebox-prefill-8k-roctx"
test ! -e "$profile_output" || { echo 'Choose a new diagnostic output directory'; exit 1; }
env DS41_PROFILE=bootstrap-mixed \
 DS41_ENGINE_BINARY=/home/llm-server/ds41-lucebox-decode/adaptive/build-mixed/luce_server \
 DS41_PORT=8142 DS41_CONTEXT=16384 DS41_CHUNK=8192 \
 LUCE_DS4_ROCTX=1 \
 LD_LIBRARY_PATH="$profile_rocm/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
 "$profile_rocm/bin/rocprofv3" --kernel-trace --hip-trace --marker-trace \
 --memory-copy-trace --output-format csv --output-directory "$profile_output" \
 -- ./scripts/start-lucebox-decode.sh \
 > records/lucebox-prefill-8k-roctx-server.log 2>&1
)
```

The profiling flags were checked against the installed rocprofv3 help. The
launcher retains its default GDB wrapper. Marker tracing supplies ROCTX symbols;
check the server log for a missing-ROCTX warning and the marker CSV for actual
`ds4.layer_range` scopes before treating attribution as available.

After the server is ready, Terminal2 sends exactly one bounded request:

```sh
/home/llm-server/llm-lab/envs/vllm-qwen27/bin/python \
 /home/llm-server/llm-lab/experiments/ds41-1017/bench_http.py \
 --url http://127.0.0.1:8142 --prompt-tokens 8192 --output-tokens 1 \
 --timeout 600 --label source-review-8k-roctx-diagnostic \
 --prompt-file "$PWD/records/source-review-8k-profile.txt"
```

The8K text artifact is the official tokenizer's first8192 raw-user tokens of the
frozen64K source prompt, decoded with special tokens preserved. Server templating
adds tokens; record actual usage, and use the full8192-token ROCTX band when
comparing against resident FFN fixtures. The16K capacity allows that overhead.
Prefix and disk caches are disabled by the launcher. Stop Terminal1 with Ctrl-C
after completion so rocprof flushes its outputs. Verify normal server exit and
retain the request/result and binary/source hashes. Do not run a64K trace until
the8K trace identifies a concrete question requiring it.

## Requested analysis

For each layer/band, report total FFN kernel time, kernel count, p50/p95/max
kernel duration and launch dimensions. Separate IQ2 gate/up, Q2_K down,
activation quantization, routing sort/task building, GLU and combine. Compare
layers0/1 against later encoder layers and the shortened decoder tail; these are
**learned-router** comparisons, not hash-layer comparisons. Compare normal vs
persistent scheduling only with identical inputs and configuration.

Existing routing CSV diagnostics read selected IDs in hybrid/fused-decode paths;
they do not currently provide monolithic8K-prefill histograms. The new adaptive
usage journal is q1-only. If profiling indicates severe grouped scheduling
imbalance, the next bounded diagnostic should sample the already produced
`expert_bounds[0..384]` after MMID sorting, using a separate asynchronous owner
and completion event. Do not introduce a synchronous read per layer in normal
serving. Desired statistics are active experts, all/active p50/p95/max routes,
top1/top8 route share, max/mean, and `sum(ceil(routes_e/64))*64/total_routes`
padding. No such histogram has been measured by this CPU-only audit.
