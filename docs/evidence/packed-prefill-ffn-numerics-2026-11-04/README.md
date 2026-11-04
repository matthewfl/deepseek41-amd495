# Actual high-level packed FFN qualification

PASS, terminal0, shared exclusive GPU flock released. No model loaded, no serving claim. Source fixture checkpoint96116aa (root mergedd31fc04), using then-current paired root graph source and archive; `command.json` records exact compile/link commands and graph/fixture/binary hashes. The fixture includes real production graph.cpp to access original static cached FFN definition; the archive does not replace that reference with the new builder.

Both learned and hash cases use four independent unequal96/97/98/99row segments, D5120/H2304/E384/R6, all384distinct compact IQ2_XXS GU/Q2_K down payloads (~3.822GB), F32 norm/router and F16 shared matrices. Full outputs, normalization, selected IDs and routing weights are bitwise equal against four original `ds4_define_prefill_ffn` graphs (all printed NMSE/maxabs0). Reference diagnostic intermediates are retained before allocation so comparisons never read reused storage.

All four full tentative journals are bitwise equal, with independent CPU route histogram/native-count checks, sample request/position/epoch/sequence/cadence checks, normalized activation/route/format checks, dropped-sample counts, and successful completion roots. Raw HIP capture of the full packed graph and replay with fresh journals also passes every check for both cases.

This qualifies the standalone high-level norm/router/shared/packed-bulk/separate-capture graph for these synthetic formats and geometries. It does not qualify actual MXFP8 shared payloads, two-phase attention/HC state, coordinator/cache/journal commit, long contexts, replay eviction/owner lifetime, workspace admission, whole-model quality or throughput. No kernel timing or1600TPS claim.

Compilation and execution were scheduled after root SDK control completed, under shared exclusive flock, with no main-build mutation. Compile warnings include existing fused-verify unused variable/pinned-environment warning and a cosmetic fixture misleading-indentation warning; no compile/link errors. No further GPU work after terminal.

Reproduce with maintained runner in an explicitly released GPU window:

```sh
python3 bench/run_check_packed_prefill_ffn_numerics.py --build /home/llm-server/ds41-adaptive-runtime/build/server --source-root /home/llm-server/ds41-adaptive-runtime --output /home/llm-server/.cache/ds41-runs/packed-prefill-ffn-numerics --run
```

For the accepted run compilation was separately held under flock, followed by the same flock/timeout-wrapped binary `--run`; exact commands appear in the conversation and configured command manifest. Root kept paired libraries immutable during the test. Hashes were collected immediately after terminal; no payload/binary artifacts are committed.
