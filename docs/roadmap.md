# Roadmap and supported scope

The current baseline is a standalone DS4.1-Flash-1017 server for Linux gfx1151 on
192 GB unified memory. Preparation, HTTP serving, resident mixed-precision expert
selection, background upgrades, pressure handling, KV reuse and sampled idle
expert refinement are implemented. The four-sequence 64K benchmark meets 17/500;
[benchmark limits](benchmarks.md) remain part of that result.

The next work should be measured and independently testable:

1. Broader quality evaluation of compact experts and vocabulary shortlisting,
   including held-out streams and full-head comparisons. Improving sampled expert
   error does not by itself establish whole-model quality.
2. More workload coverage: natural long documents, longer output streams, concurrent
   requests and pressure transitions, with repeatable acceptance and residency data.
3. Faster MTP execution. Native small-batch expert projections may permit HIP
   capture, but production support needs typed weight/graph ownership, exact
   dispatch qualification and invalidation before retirement. An experimental
   fixture is not a completed serving feature.
4. Additional exact HC fusion, provided aliasing, reductions, retained state and
   allocation pricing remain correct. Avoid introducing hidden scratch owners or
   barriers for a small nominal kernel gain.
5. Continue toward 750 prefill and 20 decode tokens/s using current profiles and
   realistic component budgets. Prefer existing library kernels when they fit the
   actual precision and matrix shapes; test small kernels before loading the model.

The last two kernel prototypes and a q4 vocabulary-batching prototype are retained
as unapplied research patches on `develop`. They are not selectable production
features. Existing public experimental controls—full versus binary vocabulary,
binary history indexing, MTP on/off and near-tie acceptance—are documented in
[configuration](configuration.md).

Other GPU architectures, operating systems, checkpoint families and concurrent
throughput have not been qualified by this benchmark. Shared internal helper
names inherited from Lucebox do not imply those models are supported by this
server. Publishing this source does not publish model weights or install a service.
