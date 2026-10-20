# Initial complete-runtime sequence quality screen

2026-10-20. This is a baseline for the new adaptive-quality work, not acceptance of
model quality and not evidence that the idle worker has improved any expert yet.

Four short plain-text continuations were evaluated at four positions each:
arithmetic, Python factorial completion, factual completion and translation.
`tests/fixtures/sequence-quality-prompts.json` contains the public prompts. The
reference preserves released official FP4/FP8/BF16 encodings through the existing
Python reference target. The candidate is the immutable combined fast engine
`693305c`, with compact IQ2/Q2 experts and no new idle requantization.

The teacher greedily chooses continuations. Both sides receive the exact same
recorded token IDs; no HTTP template or decode/re-tokenize round trip intervenes.
The reference continues its KV state, while this initial candidate probe recomputes
each full short prefix through its configured prefill path. Thus the comparison
includes prefill/continuation arithmetic differences; it does not isolate expert
weight quantization or measure the fast decode graph. Subsequent qualification
must include actual decode, standard chat templates and longer contexts.

## Results

- 16 full-vocabulary logit vectors, each containing 129,280 values.
- Top-1 agreement: **11/16 (68.75%)**.
- Mean reference-to-candidate KL: **0.865067 nats**, over the full vocabulary.
- Mean total variation: **0.262535**.
- Mean top-20 overlap: **0.58125**.
- Reference-greedy continuation NLL: **0.543134** for the reference versus
  **1.992908** for the candidate. These teacher-selected continuations are not
  held-out corpus perplexity; their exponentiated scores must not be described
  as a representative language-model perplexity result.

| Case | KL range over four positions (nats) | Top-1 matches |
| --- | ---: | ---: |
| Arithmetic | 0.0533–1.7213 | 3/4 |
| Code | 0.0007–0.0309 | 4/4 |
| Factual | 0.4310–4.1902 | 2/4 |
| Instruction | 0.0910–2.3714 | 2/4 |

Top-1 disagreement is not automatically a wrong answer: punctuation, capitalization
and alternative continuations can change it. This small screen is insufficient to
judge practical answer quality. Conversely, agreeing on the winning token does not
rule out a large distribution shift. Preserve both metrics and inspect task answers.

## Evidence and interpretation

- `records/adaptive-official-teacher-manifest.json` records source identity,
  runtime revision, exact prefixes, reference choices and full-logit checksums.
- `records/adaptive-official-teacher-token-prefixes.txt` is the exact candidate input.
- `records/adaptive-initial-sequence-quality.json` contains position metrics and
  full-distribution aggregates. Full binary logits stay locally under
  `cache/quality/native-sequences-20261020` and `cache/quality/native-fast-20261020`.
- Teacher and candidate processes exited normally. The native quality probe held
  the shared GPU lock and ran under the owned memory guard; no signals were sent.
- Four CPU metric tests cover a known KL/NLL distribution and reject changed
  prefixes, corrupt reference files and nonfinite candidate logits.

The teacher is an official-encoding reference implementation, not an unavailable
all-BF16 checkpoint or an independently hosted oracle. Its inherited model-semantic
coverage and official-operator validation remain part of the reference trust chain.
The earlier upstream top256 teacher artifact is not substituted for full logits.

Next isolation: compare actual continued decode; control the routed expert format
while retaining identical dense/attention arithmetic; assess candidate publications
before/after on held-out prompts, older workloads and long contexts. Do not label
a local expert NMSE improvement a verified improvement in generated-sequence quality.
