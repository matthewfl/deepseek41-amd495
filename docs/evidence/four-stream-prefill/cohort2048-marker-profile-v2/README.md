# Actual 2048 cohort marker profile, four fresh16K requests

Launcher27979/controller93067/native322823 terminated0 after successful four-member2048 formation. CPU analysis61416 terminated0. This is an instrumented16K diagnostic, not128K/1600TPS qualification. Runtime/launch/environment/clock/complete SDK CSV receipts remain in the source directory recorded in summary.json; full analysis hashes are retained.

Fresh throughput378.7589aggregateTPS: wall173.02827s, GPU union147.68842s, uncovered wall25.33985s. Compact expert GU+down50.33668s, native expert FFN10.67977s, dense GEMM35.90292s, total attention21.04313s, conversion9.81603s. These name families identify work, not hardware utilization or dependency critical path.

Phase exclusive host/GPU seconds: prepare92.04838/72.69411; packed compute75.94212/72.59116; finish3.23984/2.23115. Packed build0.00591s, allocation0.07371s, retirement0.01783s. Prepare contains dense/attention/indexer/HCpre/Engram application plus existing fences and retirement. Its19.35427s difference between host range time and GPU kernel occupancy is a diagnostic localization, not automatically removable CPU or IO time. The allocation scopes do not explain the25.34s global uncovered wall.

Exact closure: exclusive host pieces sum to the raw320 parent layer intervals171.901376208s. Assigned GPU unions147.518245079s plus unassigned0.170179563s equal total147.688424642s exactly. No kernel crossed host phase boundaries. There were no Engram-not-ready poll markers; this does not mean no Engram IO occurred, only no readiness yield was observed at that coordinator check. Fresh BOOTTIME/MONOTONIC translation was0ns with70ns endpoint uncertainty.

The run confirms both GPU math and preparation-side gaps remain substantial; no single measured minor allocator optimization can supply the4.22x needed to1600TPS. Comparing against1024's earlier profile does not isolate chunk size because attention/backend versions and instrumentation differ.
