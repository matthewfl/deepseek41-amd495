# HCpost canonical boundary borrowing

Opt in with `LUCE_DS41_HC_POST_BORROW_BOUNDARY=1` and the existing `LUCE_DS41_HC_POST_INPLACE=1`. HCpre borrowing is independent (`LUCE_DS41_HC_PRE_BORROW_INPUT=1`). This removes the HCpost entry/exit device copies only when a canonical F32 HIP residual window can be bound before graph allocation. Unsupported paths retain copies: short tails, owner/cluster/pipeline modes, logits requests, incompatible layouts and devices.

The cache identifies the complete external buffer/data window, backend device, type, shape and strides. Changes retire captured graphs before rebuilding. All borrowed HC caches retire before the canonical owner frees its buffer. Before replacing a private HCpost parent, both HCpre borrowers retire their contexts/captures while preserving gallocr allocations. Private arena overlap is a hard failure before reset; retained HCpre arena identities cover fresh headers after metadata reset. Failed backend binding fails closed.

## Component validation

`python3 adaptive/build_hc_post_fixture.py` builds one CPU translation unit including the actual production builders, linking frozen baseline libraries read-only. Final executable hash directory: `adaptive/build-hcpost/787556b7f6cff18c`; manifest records source hashes and exact commands. Run under the shared suite flock and GDB, for example:

```
flock -w 120 /home/llm-server/llm-lab/run/suite.lock timeout 600 gdb -batch -ex run -ex 'thread apply all bt' --args adaptive/build-hcpost/787556b7f6cff18c/check-hc-post 8192
```

Five A/B/A/B/A nonzero-offset windows, four replays each, compare the entire parent bitwise with the copied reference after every computation; outside-window canaries are included. Validation readbacks are outside both timed sections. Baseline includes required device input/output copies; borrowed includes any window rebuild. Tests also cover17-token fallback, actual HCpre borrowing from a private17-token HCpost followed by canonical8192 replacement, joint capture retirement, retained-private-pre-arena fresh-source rejection after reset, old-private-post source rejection, and injected partial backend-binding failure.

Final GDB runs at17/64/8192 exit normally. At8192, boundary median was30.8096ms copied versus15.8359ms borrowed including rebuilding; cached medians30.8335 versus15.7438ms. Parent hash `fa6f0c88cab8b3c0` matches all prior qualified runs. These are isolated HCpost component results, not a full-model throughput claim. Original trace attributed1.9684s to the affected copies; combined production testing remains necessary.

Pinned owner memory contracts and model numerical precision are unchanged. This intentionally writes the canonical residual in place after the preceding synchronized HCpre computation.
