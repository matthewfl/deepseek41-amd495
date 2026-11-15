# Request-owned workspace forecast

The scheduler forecasts one pending text bulk request's known full prefix plus
its next-token position. It does not reserve the configured maximum context or
combine all queued requests. Slot generation changes and retirement cancel the
uncommitted forecast; metadata jobs may finish into the immutable proof cache.

A complete preferred-row proof supplies the target capacity. Its extra bytes
(up to 16 GiB) enter `BaselineGrowthAdmission::future_workspace`, independently of
MTP/vision and cold-pool refill promises. Ordinary allocation guards and existing
loan/pressure observers see the same aggregate reserve. Publishing a forecast
sets no MTP freeze, changes no execution geometry and allocates no KV/payload.

The existing pressure demotion path selects low-frequency current owned experts
and prepares IQ1 replacements on its existing worker. Pending net replacement
bytes and retirement receipts prevent duplicate selection. Unavailable telemetry
orders no forecast eviction. Existing pressure recovery cancels pressure-owned
unpublished work after a forecast is withdrawn; an already-published replacement
remains a normal adaptive tier. No separate victim policy or hidden fallback is
introduced.

At a canonical scheduler boundary a fresh physical sample must fund the complete
aggregate reserve, with baseline coverage ready and no severe cancellation. Bank
expansion shares the ordinary-allocation funding mutex, acquired without waiting
for a loader. The bank promise increases before the forecast promise disappears;
monitor epoch validation excludes that transient double-charge window. There is
no credit from queued work, descriptor publication or graph-held old payloads.
Only later does the existing funded-row owner transition publish larger geometry.

The scheduler reselects request/generation ownership both before and after
control arbitration. Required history growth clears the optional promise while
it owns the transition; if that transition completes at the boundary, the
still-owned forecast is refreshed before the next ready quantum executes. No
pending-request pointer is carried across the control call. Completion or slot
reuse clears the promise. The actual scheduler/backend regression fails with
pre-control-only ordering and passes with this refresh under GDB.

Required history growth, vision and draft transitions take priority over the
forecast. An unfunded forecast never changes readiness or starts a resource wait.
A bank expansion that has already committed follows the existing funded-bank
retention policy when its originating request completes or cancels. This can
reduce memory available for native promotions; qualification must measure that
tradeoff rather than assume a throughput or FP4-share improvement.

Validation in the isolated worktree is CPU-only: ledger saturation/independence,
exact target funding, delayed-retirement deficits, conservative promise transfer,
request slot reuse, and cancellation; production TUs receive syntax checks.
Actual pooled preparation, graph-reader retention and throughput require the
manager's separately scheduled synthetic GPU and serving qualification.


## Integration status

The development branch includes the implementation and builds the full server.
Five focused CPU suites (startup admission, history admission, hot policy, pair
queue and frequency decay) pass in 0.36 seconds. The isolated implementation
also passed its two CPU suites with ASAN/UBSAN and five production translation
unit syntax checks. These checks do not establish live asynchronous funding.

The existing model-free GPU row-lifecycle fixture now includes real backend
forecast calls. It checks both a freshly fundable target and a deliberately
unfunded logical promise: existing inference readiness stays true, future
history does not become executable merely because it was forecast, repeated
polls do not accumulate reservations, cancellation removes only the future
promise, and an already committed bank remains admitted. Its loader throws if
called on the owner. The fixture passed in the subsequent exclusive GPU session under GDB with
normal exit (qualification artifact `forecast-lifecycle-gpu.log`). This proves
the covered backend transitions, not serving throughput or pooled preparation
performance. The warm server was stopped for these tests; the forecast and
recency fixes have not yet been deployed to serving.
