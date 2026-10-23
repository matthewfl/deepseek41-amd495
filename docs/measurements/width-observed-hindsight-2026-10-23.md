# Observed-round hindsight width schedule

A CPU-only diagnostic combined the recorded rounds from the five HEAD1 cases in the current-kernel width grid. All five produced the same 511 output tokens. Each recorded round becomes an edge from its starting output position to its ending position, priced by its measured duration. A forward shortest-path calculation chooses the cheapest complete path through these recorded edges. The HEAD2 case is excluded because its tokens diverged.

The hindsight path reaches **17.031 TPS**, versus **14.073 TPS** for the best measured whole case. It uses 218 rounds and 30.005 seconds: 60 fixed-q3, 44 fixed-q2, 29 fixed-q4, 5 fixed-q5 and 80 adaptive-case rounds. This is a diagnostic estimate, not an engine benchmark or a passing goal result.

The calculation knows future acceptance and costs. It omits switching and policy overhead and does not prove that mixed batching preserves the intermediate KV/features of its source cases. It also has no edges for unobserved start-position/width combinations, so it is not an upper bound on all conceivable schedules. Normal adaptive residency was not exercised by this grid.

Even this favorable recorded-edge combination only narrowly crosses 17 TPS. It supplies no practical width-only solution; the current priority remains a substantial reduction in actual component time. The exact input digest, chosen path and limitations are preserved in [the JSON artifact](width-observed-hindsight-2026-10-23.json). No GPU work or model loading was needed.
