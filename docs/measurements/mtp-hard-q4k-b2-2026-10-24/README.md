# Dense Q4_K MTP on the hard B2 capture cohort

**Comparison limitation discovered afterward:** the converted integer storage
also bypassed the native FP8 input-QAT predicate in `dspark_linear_input`.
Reference-linear mode still performs BF16 boundaries and other reference QAT,
but these converted dense inputs lacked their original FP8 stage. Thus this
screen compares two weight *and activation* paths; it does not rule out a
corrected Q4_K/Q8_0 recoding that preserves original input semantics. An explicit
per-tensor source-precision policy is being implemented before retesting. Raw
measurements below remain valid for the tested artifacts and code.


The existing dense-Q4_K artifact was screened against a fresh native control on
all 78 captured states. No target weights were loaded or changed. Both runs
completed with exit 0, using the same BF16 head and 1,024-candidate draft head,
reference linear arithmetic, QAT off, input RMS off and effective block two.
Original capture provenance is preserved; result rows identify the tested draft.

| Phase / variant | Uncensored states | First proposal correct | Accepted-prefix lower–upper | Mean core + head |
| --- | ---: | ---: | ---: | ---: |
| Cold native | 51 | 43 | 75–75 | 13.204 ms |
| Cold Q4_K | 51 | 40 | 67–67 | 11.047 ms |
| Continued native | 25 | 20 | 36–36 | 13.209 ms |
| Continued Q4_K | 25 | 21 | 37–38 | 11.113 ms |

Q4_K saves about 2.16 ms of cold proposer time, but loses eight accepted-prefix
tokens on the cold cohort. Its fixed-state yield proxy falls from 126 to 118
(seed plus accepted prefix), a 6.35% loss. That is much larger than the roughly
1.6% round-cost saving suggested by a 135 ms serving round. These proxies are
not rollout TPS, but they do not justify a full-model Q4_K qualification for the
current cold bottleneck. The format has not been promoted.

Censored terminal rounds are excluded from yield sums. A changed first proposal
can make the second target label unavailable; continuation therefore has an
explicit upper bound. No rows were filtered for matching the native proposals.
The native replay again had the previously documented cold-042 second-proposal
mismatch; both native alternatives are wrong there, so the accepted prefix is
unchanged. Timings are Q4_K then native, three warm repetitions per state, not an
ABBA causal measurement. The target remains strictly verified in serving; this
experiment evaluates proposal usefulness rather than final-answer quality.

Raw records and artifact paths are linked by `summary.json`. The diagnostic now
supports explicit `--draft`, separate output directories, and B2-only screening;
the original capture files were not modified.

Context-cache limitation: this screen resets the draft runtime cache for each
case and projects all 128 captured context-feature rows. Normal serving enables
`LUCE_DS4_DRAFT_CONTEXT_KV_CACHE` and usually projects only newly committed rows.
The measured proposer differences above therefore cannot forecast steady-state
serving savings, and the percentages against a serving round are illustrative
comparisons, not predicted speedups. Enabling the cache while retaining per-case
resets would not resolve this difference. The cold-042 replay mismatch remains
unexplained; full-context versus incremental projection is a hypothesis, not a
confirmed cause.
