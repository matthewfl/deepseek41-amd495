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
