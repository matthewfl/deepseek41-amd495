# Two-table Engram I/O scheduling screen

2026-10-24. No production patch proposed: simultaneous table submission does
not provide a material q3/q5 saving in this bounded screen.

The actual tables are `blk.1.engram_embd.weight` and
`blk.14.engram_embd.weight`, embedded in the same prepared GGUF at byte offsets
4,280,516,608 and 125,816,897,536, respectively. Metadata reports 384,006,168 and
384,016,682 rows, each264 bytes. The screen uses those exact offsets and row
geometry. Existing expert-route captures do **not** contain Engram row IDs;
these are deterministic uniform row IDs with controlled duplicates, explicitly
not a recorded request replay. Each table is independently sorted/deduplicated.

Both variants use unchanged current `ReadOnlyFile::read_batch`, one reusable
256-entry registered-buffer scratch, and buffered reads. Serial performs two
batches; combined concatenates the two offset lists into one batch. No new
threads, ring implementation, direct-I/O policy or precision changes. A separate
`pread` oracle verifies every returned payload byte. Hashing and MXFP8 decoding
are outside timing and unchanged by the proposed scheduling idea.

Twelve trials per width, AB/BA order alternated. Median wall microseconds:

| q | warm serial | warm combined | targeted cold serial | targeted cold combined |
| --- | ---: | ---: | ---: | ---: |
| 1 | 20.94 | 20.81 | 1145.15 | 907.44 |
| 2 | 40.30 | 40.59 | 1811.76 | 1553.92 |
| 3 | 56.31 | 60.02 | 2504.75 | 2385.36 |
| 4 | 73.24 | 74.71 | 3279.76 | 3154.46 |
| 5 | 102.00 | 112.22 | 4017.57 | 4035.27 |

All240 measurements pass byte equality. q3 targeted cold saves only119us
(4.8%), and q5 regresses. This does not support recovering the normal runtime's
approximately1.8–6.7ms exposed Engram wait. The q1/q2 isolated saving is below
0.26ms, insufficient to justify a new production reader/lifetime surface.

Warm runs explicitly preload only selected records; `/proc/self/io` reports
zero `read_bytes` during every timed warm batch. Targeted cold uses advisory
`POSIX_FADV_DONTNEED` on only the selected aligned4/8KiB ranges immediately
before each variant. No global dropping, model loading, GPU work, settings
changes or unrelated file eviction. Advisory eviction is not guaranteed cold;
measured kernel `read_bytes` are recorded instead. Across12 q3 trials each
variant reports6,918,144 bytes, equal per trial and variant. These are kernel
storage-accounted reads, **not** proof of physical NAND transfers or NVMe cache
misses. CSV also records requested264B payload and submitted aligned page bytes
separately; duplicate page submissions are not assumed to imply duplicate
physical transfers.

Root qualification had terminated and no server process remained before the
read screen. All execution held the campaign shared flock. Source compiled
against root current transport implementation, read-only; own binary/output
only. Reproduce after ensuring model-serving work is idle:

```
python3 tools/diagnostics/screen_engram_two_tables.py /path/to/the/same/model.gguf
```

The offsets are specific to the campaign prepared
`ds41-iq2-iq2-q2k-native-row264-v1/model.gguf`; do not apply them to a different
layout. CSV evidence: [warm](evidence/engram-two-table/warm.csv),
[targeted cold](evidence/engram-two-table/cold.csv).

## Forced asynchronous submission follow-up

A separate ABBA screen added `IOSQE_ASYNC` to both existing fixed-buffer read
submission sites in a generated diagnostic source copy. Production transport
remains unchanged. The same fixture and exact byte oracle passed all960
measurements. Serial q3 targeted-cold medians were2.472/2.444ms for baseline
and2.371/2.370ms forced asynchronous. Warm q3 rose from53.2/49.9us to190.2/195.4us.
This does not justify a production patch or support the hypothesis that implicit
submission blocking accounts for the full runtime wait. Raw artifacts remain in
`~/.cache/ds41-runs/engram-forced-async-screen/`; per-width summaries and artifact
hashes are in [the measurement record](measurements/engram-forced-async-2026-10-24.json).
This screen changes no hardware settings and loaded no tensor weights.
