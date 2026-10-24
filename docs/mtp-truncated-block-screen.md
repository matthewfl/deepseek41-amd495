# Offline MTP block3/4 proposal screen

2026-10-24, gfx1151. One7.404GiB native MTP artifact loaded in6.74seconds;
no target loaded. Same encoded weights, activation flags and tied BF16 head.
32 existing real q3 draft inputs (128target-feature context rows) replayed with
blocks3,4,5. Head always produces exactly two recursive Markov-corrected
proposals using the existing1024-candidate production helper. Each block keeps
the original seed and first block-1 mask embeddings. Bidirectional conditioning
changes: this is an approximate drafter experiment, not equivalent block5 math.

Block order rotates by case. Graph rebuild/one warmup excluded; three synchronized
forward-plus-head repetitions per case/block yield medians. All feature uploads
and output readbacks remain inside forward timing. Actual APIs synchronize before
returning; final explicit backend synchronization also drains each repetition.
Mean of32 case medians, milliseconds:

| Block | Draft core | Core plus fixed-q3 head | Paired saving vs5 |
| --- | ---: | ---: | ---: |
| 5 | 14.255 | 16.428 | — |
| 4 | 12.422 | 14.611 | 1.817 |
| 3 | 11.741 | 13.891 | 2.538 |

All32 first-two proposal chains match the recorded native block5 chains for
all three widths. Captured accepted-draft prefix sums are60/64:29cases accept
both,2accept one,1accepts none. This is a correlated post-timed capture family,
not representative serving yield. Every repeated input is deterministic.

Captured later target labels are conditioned on the old proposal chain. The
screen explicitly reports a lower/upper prefix bound if a changed first proposal
corrects an old wrong first proposal; its second target label would be unknown
without loading the target. No such unknown branch occurred. Target quality is
preserved only by unchanged strict target verification in a prospective serving
integration; this screen alone proves neither end-to-end quality nor TPS.

Reproduce under the campaign flock (script builds only its own standalone object
and executable, linking existing native libraries read-only):

```
flock /home/llm-server/.cache/ds41-gpu.lock \
 python3 tools/diagnostics/screen_mtp_block.py
```

Optional paths: DS41_NATIVE_ROOT, DS41_DRAFT_CAPTURE_MANIFEST and
DS41_DRAFT_HEAD_BF16. Execution capped90seconds, no model target initialization.
[Raw96case results](evidence/mtp-block/results.json) and
[loader/runtime log](evidence/mtp-block/run.stderr) retain provenance.
