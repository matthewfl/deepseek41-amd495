# High-level packed FFN numerical qualification fixture

Prepared, **not compiled or executed yet** while the SDK/full-model control owns the GPU. No numerical pass or serving quality claim.

`bench/check_packed_prefill_ffn_numerics.cpp` includes actual production `deepseek4_graph.cpp`, as existing metadata/phase tests do, to compare the new public high-level adapter with four **original `ds4_define_prefill_ffn` reference graphs**. It does not duplicate normalization, learned/hash routing, shared-FFN or combine equations. Diagnostic reference normalized/IDs/routing tensors are marked outputs before allocation so comparisons never read recycled intermediates.

Two cases: learned routing and caller-provided hash IDs. Four distinct unequal input owners96/97/98/99rows, D5120/H2304/E384/six unique routes; actual F32 norm/router plus F16 shared gate/up/down weights. Random compact expert blocks reuse the existing bulk probe generator: all384experts have distinct addresses/scales/codes, IQ2_XXS GU and Q2_K down (~3.822GB). This is a bounded synthetic numerical test, not full model loading or a new kernel benchmark. It does not qualify actual MXFP8 shared payloads or model logits.

Checks planned in the executable:

- Full output, normalized input, IDs and routing against original persegment graph; strict bitwise equality, finite/nonzero signal and NMSE/maxabs printed.
- Entire independent journals bitwise; independently reconstruct route histograms/native counts and check sample request/position/epoch/cadence/sequence, normalized values, selected routes, formats and dropped-sample counts.
- Each capture completion status and full raw-HIP graph replay with fresh journal headers; no GGML ROCTX callbacks or per-stage timing claims.

Runner `bench/run_check_packed_prefill_ffn_numerics.py` derives one private fixture compilation and link from configured paired build recipes, never invokes the main build. It records source/binary hashes and exact commands. Build is intentionally a large graph translation-unit compile: schedule after the current control ends. `--run` explicitly acquires the shared exclusive GPU flock with180s timeout; authorization/release still required before invoking it. Keep paired libraries immutable during the run, as with other integration fixtures.

```sh
python3 bench/run_check_packed_prefill_ffn_numerics.py \
  --build /home/llm-server/ds41-adaptive-runtime/build/server \
  --source-root /home/llm-server/ds41-adaptive-runtime \
  --output /home/llm-server/.cache/ds41-runs/packed-prefill-ffn-numerics
# Add --run only during an explicitly released shared-GPU window.
```

Source-only validation: Python runner `py_compile` and `git diff --check` pass. Two-phase attention/HC equivalence, coordinator cache/journal commit, physical workspace admission, long-context behavior and whole-model quality are separate gates.
