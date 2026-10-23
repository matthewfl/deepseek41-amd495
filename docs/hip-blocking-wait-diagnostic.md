# Private HIP blocking completion-wait experiment

Normal post-timing CPU evidence shows native application completion waits dominate its sampled CPU; this is not removable GPU execution. `--hip-wait-mode {default,blocking}` makes a bounded comparison possible. Default is unchanged. The qualifier sets private `LUCE_DS41_HIP_BLOCKING_WAIT=0/1` after environment sanitization and records mode/environment. Blocking requests must produce exactly one verified startup record matching the explicit HIP target and schedule bits4 before any warmup/timed request.

The dedicated server invokes `configure_private_hip_wait_policy` immediately after process pinning, before `load_model`, `prepare_backend`, device discovery or model loading. Enabled policy requires explicit single `--target-device hip:N`; auto, multi-device, negative ordinal and non-HIP configurations fail clearly. Unset/0 performs no HIP call and does not validate placement, preserving default behavior.

The hook saves the current device, selects the requested device if necessary, reads existing flags, replaces only `hipDeviceScheduleMask` bits with `hipDeviceScheduleBlockingSync`, sets and rereads actual flags, verifies both schedule and preserved other bits, logs device/previous/requested/actual flags, then restores previous device selection. API errors or mismatches fail startup; no silent yield/default fallback. It does not alter stream ordering, precision, cache/rollback ownership, kernel dispatch or SDK/HSA-owned pollers. Application and graph execution continue using their existing synchronous completion boundaries. Later code must not override the selected flags.

Actual tiny HIP startup test passed on gfx1151: the hook was the first HIP-use entry, and its internal GetDevice/GetDeviceFlags calls before setting flags succeeded. Device0 previous1, requested4, actual4; a nonblocking stream GPU-filled memory, synchronized and CPU-verified it, and flags remained4. Build+run0.315seconds under the shared flock. Nonzero-device hardware was not available; selected-device save/restore is source-reviewed, and placement/bit policy is covered by CPU tests. Installed HIP documentation describes flags2/4 as synonyms, but local measured behavior differs; this experiment explicitly requests/verifies4, never substitutes2.

CPU tests passed parsing, invalid values, all placement combinations, preserving non-schedule flags, detecting schedule/non-schedule mismatches, and disabled no-HIP behavior. Qualifier Python compilation and `--help` passed. No full model was loaded by these tests and no normal performance improvement is claimed. Micro evidence suggests CPU/power saving but possible0.14–0.22ms short-sync latency versus≈0.014ms baseline, so full normal timing and post-timing CPU evidence must decide promotion.

```sh
g++ -std=c++17 -O0 -Iruntime/src tests/runtime/check_hip_wait_policy.cpp -o /tmp/check_hip_wait_policy
/tmp/check_hip_wait_policy
# Only with the coordinated shared GPU/build flock held across build/run:
g++ -std=c++17 -O0 -DGGML_USE_HIP -D__HIP_PLATFORM_AMD__ -Iruntime/src -I/opt/rocm/include \
  tests/runtime/check_hip_wait_policy_smoke.cpp -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -lamdhip64 -o /tmp/check_hip_wait_policy_smoke
/tmp/check_hip_wait_policy_smoke
```
