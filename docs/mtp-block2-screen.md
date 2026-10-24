# Minimum q3 MTP block2 screen

Follow-up2026-10-24. Production padding inserts a dummy hidden row, then the
head reads after that row. Fixed q3 therefore consumes core rows0 and1, allowing
block2 (two output states) to propose both tokens. The original block>=qcap
experiment guard was conservative. Block2 changes bidirectional conditioning;
it is not a claim of equivalent drafter mathematics or fewer target checks.

The same32-real-input offline runner compared2/3/5, one native7.404GiB MTP
weight load plus existing tied head; no target model. Block order rotated per
case, one warmup excluded, three repeated synchronized forward-plus-fixed-q3
head timings per case. Mean of case medians, milliseconds:

| Block | Core | Core+head | Paired saving vs5 |
| --- | ---: | ---: | ---: |
| 5 | 14.262 | 16.431 | — |
| 3 | 11.739 | 13.883 | 2.547 |
| 2 | 11.078 | 13.184 | 3.246 |

Block2 saves an additional0.699ms versus3. All32 recursive first-two proposal
chains are identical across widths and match the original recorded block5
chain. Captured prefix totals remain60/64, with31first-token matches and no
unknown conditional-label branches. Repeated inputs remain deterministic.
This correlated capture family does not establish all-input identity or serving
acceptance; unchanged strict target verification must protect any integration.

Run the existing standalone driver under the shared flock with
`DS41_MTP_SCREEN_BLOCK2=1`; unset it to retain the original3/4/5 screen. Same
reference-linear1/reference-QAT0/input-RMS0 and mapped native artifact flags.
GPU execution remains capped90seconds, with no full target load. Raw results
and runtime log are in [evidence](evidence/mtp-block2/results.json).
No production guard or execution policy changed in this evidence leaf.
