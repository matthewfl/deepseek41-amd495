# Selected decode system tracing

The qualifier accepts `--profile-sdk PATH --profile-mode system
--profile-decode-only`. This collects HIP/HSA API, kernel and marker events
inside the existing decode collection regions. Kernel-only mode remains
available. Both modes are diagnostic and cannot qualify headline performance.

Before enabling this combination, a tiny existing GPU fixture ran with the
installed SDK under the shared GPU lock. It exited zero and recorded only the
selected kernel, four HIP API events, thirteen HSA events and the Resume/Pause
control markers. All tables had valid timestamps within the selected interval.
The command, log and proof are retained in
`~/.cache/ds41-runs/selected-system-smoke-v1/`. No model was loaded or native
runtime changed. This verifies collection and clean flushing, not independent
alignment to host CLOCK_MONOTONIC; model analysis must still establish that
alignment and distinguish profiler overhead from normal execution.

The previous argument guard admitted selected kernel tracing only. The SDK
smoke now supports admitting selected system tracing too; a missing SDK still
fails before startup. The three maintained profile-policy tests pass.
