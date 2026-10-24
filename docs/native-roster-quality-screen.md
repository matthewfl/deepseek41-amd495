# Quality evidence needed for native-roster replacement

Strict verification follows the currently published mixed target. It does not
prove that replacing one native expert with another improves model quality.
Frequency coverage, acceptance, codec identity and synthetic kernel oracles are
not substitutes for a matched quality comparison.

## Available mechanisms and limitations

`expert_sample_export.cpp` already exports real5120-F32 activation vectors,
routing weights, request/position/precision identities and heldout splits.
Export is bounded to one focused expert and four24-record cohort slots, and
runs during idle maintenance. `expert_candidate_eval.cpp` provides official
native and compact weighted-FFN evaluators; `check_candidate_native_oracle.cpp`
checks the independent arithmetic against the native kernel. Existing local
requantizer error evidence concerns its compact proposals, not the aggregate
quality of a replacement roster. The sample exporter requires multiple distinct
requests and does not automatically cover every promoted/demoted expert.

The sequence-quality monitor computes teacher NLL/KL/TV/top1 and validates a
source-bound teacher manifest. However, `sequence_quality_owner.cpp` explicitly
rejects paged attention, and its publication gate concerns compact proposals.
It cannot simply be enabled for the current paged HTTP qualification.

Existing eight q3 route captures contain selected IDs, weights and format bytes;
they lack real FFN inputs and before/after roster content identities. Those
captures establish coverage, not weighted output error.

## Smallest useful real-input experiment

Extend the existing explicitly armed, untimed typed-FFN capture to retain
`typed_ffn->src[0]` as well as its current selected-ID/weight outputs. At official
D5120, q3 and40layers, the input vectors total2,457,600bytes per capture. Record
source hashes and before/after roster content manifests; do not retain old
native Storage owners, since doing so would prevent replacement retirement.

Collect both pre-policy and post-policy input states from heldout requests.
Cross-score each fixed roster on the **same** captured inputs from each state,
including promoted experts and their demoted victims. Stream bounded expert
payloads offline; no full-model reload is necessary for this local diagnostic.
Use official native output as reference and the actual encoded compact/native
arithmetic for each roster. Route weights must enter the native oracle before
hidden quantization, as in `official_ffn`; multiplying an unweighted native
output afterward is not the same calculation.

Report error energy/reference energy per request, layer, expert and changed
pair, with max absolute error and finite checks. Where all routed outputs are
available, also compare the summed weighted FFN output to expose cancellation
between expert errors. This is stronger than codec/coverage evidence, but it is
still conditioned local evidence: altered upstream states and nonlinear
whole-model behavior require an additional task or NLL check.

## Cached teacher anchor

The following small files already exist under:

`/home/llm-server/llm-lab/records/ds41-prefill350/lucebox-published1017/eval/`

- `heldout_8x1024.npy`: eight raw-token contexts. Recorded SHA256 is
  `a37f66b8d90eff256fe659d0e9ce4340ec1fa100f3b0cca766a1092db1d4e4b3`.
- `teacher_8x1024.npz`: recorded SHA256
  `c6886b503baf71efb503eb3d11800009e1adb00c934a8f92ef25dfe9d7b60973`.
  ZIP/NumPy headers inspected read-only show `idx` int32[8184,256],
  `lp` float32[8184,256], scalar aggregate NLL and token count.
- `teacher_kl.json`, `eval-layout.json`, and `eval-verification.json` document
 8184prediction rows, aggregate teacher NLL2.147273237987231, and top256 mass
  minimum0.551/mean0.989. These are recorded artifacts, not fresh measurements.

The cached model card identifies official FP4 teacher
`deepseek-ai/DeepSeek-V4.1-Flash-1017`; the associated quantized-model header
records source revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.
Compatibility remains **unverified**: link current prepared/native catalog
identities to that revision, validate ordered tokenizer pieces/types/scores and
special IDs, and rehash the small cached artifacts after timed work. The NPZ
contains no ordered-vocabulary hash, full-vocabulary teacher rows, or per-row
teacher NLL. Do not present it as an already compatible full-logit teacher.

The fixed mapping is context c / next-token index j to teacher row c*1023+j,
with raw token IDs and no chat template/BOS insertion. Teacher top256 log
probabilities permit an explicitly partial top256 divergence, not full KL.
Candidate/baseline NLL on identical heldout next-token labels remains useful
without a full teacher distribution. Preselect positions across all eight
contexts before inspecting scores; a small subset is a smoke test, not a broad
non-regression guarantee.

## Existing execution paths

- The daemon command `generate <counted_i32_file> <n_gen> <output_file>` accepts
  raw token IDs through `GenerateRequest.prompt`. Existing private forced-decode
  knobs dump full vocabulary logits for1..32forced outputs, but require
  speculation disabled and the contiguous `do_decode` path.
- `DeepSeek4PagedTargetRound::verify(raw_ids,count,...,want_full_logits=true)`,
  `logits()` and `commit()` already provide the required paged owner-side
  primitive. A post-timed private diagnostic can reuse this API; a new public
  serving endpoint is unnecessary. Current HTTP does not expose raw-ID scoring
  or token log probabilities.
- `/home/llm-server/llm-lab/benchmarks/quality-smoke.py` contains three fixed-answer
  HTTP checks (391, green,58). These can catch gross regressions cheaply after
  timing, but cannot certify a roster's general quality.

No model/GPU/build or weight hashing ran for this source audit. Only small
metadata and archive headers were inspected; recorded teacher hashes were not
revalidated during the live qualification.
