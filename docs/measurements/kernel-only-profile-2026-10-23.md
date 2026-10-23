Kernel-only qualification uses `--profile-sdk /path/to/SDK --profile-mode kernels`.
The default remains `system`. Kernel mode requests SDK `--kernel-trace` only and
does not enable LUCE_DS4_ROCTX; all SDK runs remain ineligible for headline rates.
TIMING emits one terminal `[ds4-spec-summary]` per initialized serial session,
with actual steps/generated/proposed/accepted counts, ok/stop status and explicit
unknown cancellation status. This is not a per-round logging loop.

Analyze on CPU, without creating dummy API/marker files:

```sh
python3 tools/analyze_kernel_profile.py /path/to/run --clock monotonic_ns \
  --clock-probe /home/llm-server/.cache/ds41-runs/decode17-baseline-profile/sdk-clock.json \
  --output /path/to/run/kernel-analysis.json
python3 -m unittest discover -s tests -p test_kernel_profile.py -v
```

The historical SDK probe uniquely brackets CLOCK_MONOTONIC rather than RAW; it
is evidence for the recorded SDK/platform, not fresh clock calibration. Omitting
it labels clock choice explicit/unverified. The analyzer reports clipped kernel
union and summed times, source-name families and top kernels for each HTTP case.
Families cannot identify target versus draft roles without markers. Their unions
can overlap. GPU-uncovered wall does not establish removable CPU overhead.

A unique terminal summary must match prompt token count and fit inside the
client's MONOTONIC case window to report a native session envelope and exact
round count. The native envelope includes initialization and retirement; the HTTP
case also includes prefill and transport. No exact first-decode boundary can be
recovered from client first-output time: it is later than production of that
output, and buffered speculative output can further shift it. Rounded usage
`decode_s` is therefore not subtracted from client completion to fabricate a
phase cut. Missing, delayed-beyond-case or ambiguous summaries yield unknown
round count rather than the sampled log's largest step or a fabricated count.
Failed sessions retain `ok=0`; stop requests and unknown cancellation remain
visible. The report copies only whitelisted scalar request counts/times, never
messages or token arrays.

CPU tests exercise profile policy, interval overlap/clipping, summary ambiguity,
failed status, whitelist bounds and analysis with only the real kernel table.
No GPU or native build was performed for this analyzer leaf.
