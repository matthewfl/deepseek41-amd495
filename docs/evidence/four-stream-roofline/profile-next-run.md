# Next-startup replay-preserving kernel profile

Read-only plan, 2026-11-04. **Do not execute against live V7, attach to it,
change its environment, or replace its artifacts.** Its uninstrumented serving
measurement remains separate. The profile is separate from the throughput run.

## Prerequisites

Use a subsequent immutable launch manifest, its paired binaries,
weights and production admission plan. Preserve 401408 context capacity and
four slots. Budget the profiler's memory before launch; a profile is not an
admission exemption. Run the entire process under the shared GPU lock.

The installed working SDK overlay is
`/home/llm-server/.cache/ds41-sdk-attach-7.14`. Prior startup-wrapper evidence:
`/home/llm-server/ds41-benchmarks/four-stream-128k/synthetic-profile-v1/launch.json`.
That earlier run forced eager execution through a host diagnostic; its kernel
trace is historical attribution, not evidence that this plan preserves replay.

Current V7 has neither `ROCP_TOOL_ATTACH=1` nor a `rocp-bg-attach` thread.
Do not retry attach. The previous failure is recorded in
`fast-target-v1/profile-attach-helper.log`. A future attach-enabled startup
would need `ROCP_TOOL_ATTACH=1` (or a register library built for default attach)
from process creation. Startup collection below does not need attach support.

## Exact wrapper for the subsequent manifest

Set `SOURCE_LAUNCH` to that run's launch.json and `OUT` to a new artifact
folder, before executing this block. Do not point at a currently running
server's address/port. The manifest command remains authoritative, including
its frozen server path and quality flags.

```bash
export SOURCE_LAUNCH=/absolute/path/to/next-run/launch.json
export OUT=/home/llm-server/ds41-benchmarks/four-stream-128k/next-profile
flock -w 120 /home/llm-server/.cache/ds41-gpu.lock \
  /usr/bin/python3 - "$SOURCE_LAUNCH" "$OUT" <<'PY'
import json, os, pathlib, subprocess, sys
manifest = json.load(open(sys.argv[1]))
out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
env = dict(os.environ); env.update(manifest['environment'])
for key in ('LUCE_DS4_ROCTX', 'LUCE_DS41_INDEXER_CAPTURE_DIR'):
    env.pop(key, None)
# Keep SDK collection controls separate from per-node diagnostic callbacks.
env['LUCE_DS41_PROFILE_DECODE_ONLY'] = '1'
assert env.get('GGML_CUDA_EAGER_REPLAY') == '1'
assert env.get('GGML_CUDA_EAGER_POOL_ARENA') == '1'
sdk = '/home/llm-server/.cache/ds41-sdk-attach-7.14'
command = [
    'gdb', '--batch', '--return-child-result',
    '-ex', 'set pagination off', '-ex', 'set auto-solib-add off',
    '-ex', 'set debuginfod enabled off',
    '-ex', 'handle SIGPIPE nostop noprint pass',
    '-ex', 'handle SIGTERM nostop noprint pass',
    '-ex', 'run', '-ex', 'sharedlibrary', '-ex', 'thread apply all bt', '--args',
    '/usr/bin/python3', sdk + '/bin/rocprofv3', '--rocm-root', sdk,
    '--kernel-trace', '--hip-trace', '--marker-trace', 'true',
    '--selected-regions', 'true', '--selected-regions-ref-count', 'true',
    '--disable-signal-handlers', 'true', '--output-format', 'csv',
    '--output-directory', str(out / 'profile'), '--output-file', 'serving',
    '--', *manifest['command'],
]
(out / 'profile-launch.json').write_text(json.dumps(
    {'source_launch': sys.argv[1], 'command': command,
     'environment': manifest['environment'],
     'overrides': {'LUCE_DS41_PROFILE_DECODE_ONLY': '1'},
     'removed': ['LUCE_DS4_ROCTX', 'LUCE_DS41_INDEXER_CAPTURE_DIR']}, indent=2))
with (out / 'server.log').open('w') as log:
    raise SystemExit(subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT))
PY
```

Before launching, inspect the manifest for **all** other host capture switches
(e.g. dense capture) and leave them disabled. `ggml-cuda.cu` rejects replay
when a host capture or per-node trace observer is active. Do not silently
strip unknown production options; resolve conflicts in the new manifest.

`--marker-trace true` preloads the SDK ROCTX library. Decode-only controls
resolve `roctxProfilerResume/Pause` independently of `LUCE_DS4_ROCTX`.
Reference counting protects nested decode scopes. Collection begins only for
steps starting at position >=65536; it therefore includes late prefill above
that threshold. Filter to the subsequent decode measurement interval; this
is not a strict “all prefill excluded” gate. Stop/flush normally after the
bounded cold/warm requests so CSV artifacts complete.

## Acceptance and correlation

1. Save ready/before/after metrics and the original request driver result.
   Collect a bounded four-active continuation after caches warm; retain
   q8/q12/mixed rows, emitted counts and accepted yield separately. Do not
   compare this instrumented TPS directly with uninstrumented V7.
2. Require `[ds4-profile-decode] ... controls=resolved`, increasing actual
   `captures/replays`, and no `host_diagnostic_capture` fallback. If replay
   stops working, label the run eager; do not present it as replay attribution.
3. Preserve kernel, HIP API and marker CSVs. Use their timestamps and
   `Correlation_Id` to join launches; handle graph replay explicitly because
   multiple dispatches can descend from one `hipGraphLaunch`. Record
   per-stream kernel duration sums **and union/critical-path spans**. A kernel
   sum is not elapsed time when queues overlap. Report host launch gaps,
   synchronization and completion separately.
4. Match steady four-active host rounds by order, widths, and timestamp windows
   against `ds41-mtp-cohort` and target `full_build/full_set/full_compute/read`
   telemetry. Existing host round logs lack SDK timestamps, and per-node ROCTX
   ranges are deliberately disabled. If graph-launch boundaries cannot align
   a round unambiguously, report the bounded interval aggregate rather than
   fabricating exact q8/q12 attribution. `full_compute` is a host interval,
   not GPU duration; Engram wait is already included in input setup.
5. Aggregate kernel names without discarding template/shape distinctions:
   `ds4_flash_attn_d512_streaming_wmma_kernel` (plus the independent-query
   variants), `ds4_fa_indexed_rows_topk_kernel`,
   `ds4_indexer_score_decode_wmma_kernel`, indexer masking/top-k kernels,
   `mul_mat_vec_mxfp8` and scoped HILO variants, compact grouped gate/up/down,
   native FFN preparation/compute, shared/output combine, vocabulary and
   snapshot/journal copies. Use names actually present in this new trace;
   retain “other” so category totals reconcile. Attribute target versus draft
   only where timestamps/launch order identify them.

## Expert-usage limits

Existing journal counters record total routes and native-format4 routes
(`ds41-adaptive-ffn.cu`, output journal update). Registry deltas
`window_routes/window_hot` and `routed_total/hot_total` can estimate the
**committed** native fraction if matched before/after readbacks are available.
Subtract startup/prefill totals, handle counter resets, and wait for their
existing asynchronous readback before using final values. Published native
version/byte counts are not request-path access fractions.

The committed journal does not charge rejected verifier work. Cadence-sampled
records carry expert IDs/formats/request/position but do not provide every
query roster. They cannot establish an exact full-round multiplicity histogram
or all-compute native fraction. No existing public metric supplies those
rosters. An exact grouping histogram would need a separately qualified, bounded
replay-compatible GPU accumulator or sampled diagnostic; it is not included
in this no-code profiling plan.

Source anchors: `deepseek4_roctx.cpp` decode controls/configured callbacks;
`deepseek4_seq_engine.cpp` cohort scope/round telemetry;
`ggml-cuda.cu` eager replay host-diagnostic guard;
`expert_registry_policy.cpp` committed counter deltas;
`expert_sample_journal.h` accepted/sampled-record consumption.

## Committed route observations in subsequent builds

`backend.owner.route_observations` now exposes existing owner-snapshot counters:
`total`, `native`, `window_total` and `window_native`, with scope
`committed_journal_snapshot`. This serialization adds no GPU counters or journal
reads. The window belongs to the owner's last policy observation; it is not the
HTTP polling interval. Across resets or checkpoint/sequence changes, totals
must not be treated as monotonic process-lifetime counters. These fields help
separate native route use from the number of loaded native versions, but do
not reveal rejected verifier work or per-round expert multiplicity.

The backend translation unit passed its production compiler's syntax check.
This change is absent from frozen V7; live validation requires a subsequent
build and run. Do not expect these fields in V7 artifacts.

## Diagnose topology churn before changing the executor

The gathered key includes `compressed_emitted` (`deepseek4_graph.cpp` around
11646). That is a real dependency: non-emitting rows return before compressor
pooling, normalization, RoPE and canonical-cache publication (around 1622).
Removing the bit from the key is unsafe. A parity-independent graph would need
always-computed candidates and explicitly conditional device publication,
fixed bucketed masks/maps and the same chronological selection/state ordering.
Existing `SET_ROWS` does not define an invalid index as a no-op.

Before building that larger change, inspect actual warm replay rates, key
misses/warmups, reason-specific evictions, captured HIP-node and signature
occupancy, and bank-driven graph retirement. Six signature entries do not
prove six retained executables fit. Distinguish shape/parity churn from memory
admission failure; neither fixed q3 nor a cache-key edit alone guarantees replay.

## Maintained host interval analysis

Use the paired-round analyzer after a phase finishes:

```bash
python3 tools/analyze_cohort_timing.py /path/to/server.log \
  --streams 4 --target-tps 40 --output /path/to/cohort-timing.json
```

`--start-line` and `--end-line` select a one-based inclusive phase interval.
The tool checks target-token/verified-row pairing, excludes partial batches,
reports unmatched intervals and groups widths. Its native round rate uses
**emitted** tokens, never verified rows. It is not the shared-clock HTTP rate
and does not turn `full_compute` into GPU kernel time. Five parser/attribution
checks pass, and all29 historical V6 rounds reproduce the saved host means.
