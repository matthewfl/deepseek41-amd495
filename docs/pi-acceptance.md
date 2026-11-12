# Real pi coding acceptance test

Run the server normally, then run this test against an otherwise idle service:

```sh
python3 tools/qualify_pi.py --output /tmp/ds41-pi-test-$(date +%s)
```

This uses the installed `pi` client and its `local-ds41` provider, including its
normal tools and Responses API configuration. It creates a new isolated coding
workspace and carries one persisted pi session through three prompts: repair an
addition function, add a clamp function, and add a filtered summation function.
Each prompt asks pi to edit code, extend unit tests and execute those tests.
Independent checks validate the functions after every turn, including retention
of the earlier functionality. Tool execution and completed assistant messages
are required; client errors, cancellation, empty test discovery and deadlines
are failures.

The test waits up to 600 seconds for `/health` before starting (`--ready-timeout`
and `--server-url` configure this separately from per-prompt deadlines).

Every turn must also achieve **at least 17 output tokens/second of decode**,
aggregating its model requests as total output tokens divided by total decode
seconds. The threshold is configurable with `--min-decode-tps`. This measures
server decode, excluding prefill and time running tools. The per-turn wall-time
limit defaults to 300 seconds (`--timeout`); this also catches unusably slow
prefill/continuation. These are short coding conversations, not a substitute for
the separate 64k-context performance benchmark.

Performance evidence comes from completion records in the user service journal
(`--journal-unit ds41-server`), using a fresh journal cursor before each prompt.
Do not run other clients against the service during the test: their completion
records would contaminate this measurement. The number of completion records must match the number of pi assistant
responses. Missing/failed completion records fail the test rather than silently skipping the performance assertion. Current server logs expose millisecond timing precision; short generations
can still be noisy. Inspect the
individual request timings as well as the aggregate.

Cached continuations have separate performance guards. Any restored suffix of
64 or more tokens must log bulk prefill of the new suffix, retaining its cached
prefix. Suffixes of 256 or more tokens must achieve at least 50 prefill tokens/s,
including state transfer and workspace-history growth. Coding turns after the
first must exercise cached bulk prefill; a run that silently recomputes the whole
prompt cannot pass. The 17 TPS decode gate remains separate. These guards catch
the former 494-token suffix taking 36 seconds despite a valid cache hit.

For a longer interactive run, `--rounds 2 --min-seconds 600` continues adding
new unit-test methods in the same session for at least ten minutes. Every turn
must change a source file and all earlier behavior remains independently checked.
`--server-log PATH` reads completion records from a dedicated server log instead
of the user journal; this is used by the [expert-churn soak](expert-churn-test.md).

The output directory must be new. It retains the edited files, pi session, per-turn
JSONL events, stderr, independent test output, server logs and `report.json`,
including on failure. The script returns nonzero if any turn fails. It does not
change the user's pi provider settings. As with any coding agent, its tools run
as your user; the temporary workspace and instruction are not a security sandbox.

Fast harness regression tests (no running model needed):

```sh
python3 -m unittest discover -s tests -p test_qualify_pi.py
```

The [cached-suffix qualification](evidence/cached-suffix-bulk-20261112/README.md)
records the passing real coding run and the small GPU state-transfer reference tests.
