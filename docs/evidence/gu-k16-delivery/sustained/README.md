# Sustained paired repeat

Only host timing changed; same mode3/mode4 kernel source and exact full independent BF16 checks. Unique artifacts `~/.cache/ds41-runs/gu-k16-sustained`. Compile23550 and GDB28319 terminal0. Four rotating ABBA windows per mode, each at least150ms GPU-event time. Mode3 total731.538422ms/421launches=1.73762095ms; mode4 total681.417908ms/420=1.62242359ms,1.0710x. Both exceed600ms aggregate. Visible drift across windows remains; this is more representative than previous5×1.7ms short samples, not a universal steady-state roof. Full outputs and resources remain qualified as preceding paired control.

Offline mode4 ISA shows eight dynamic jact guard groups perK16 step, one per gate/up pair: saveexec,execbranch,restore plus conditional block transitions. The actual full128 roster takes all groups but the kernel retains them. These and inner-loop control/80stage barriers/initial decode/output epilogue distinguish the control from raw straight-line WMMA. Their presence is source/ISA evidence, not yet a measured time attribution.

Reproduce compile with `--sustained --compile` on prepare_gu_k16_delivery.py, using a new output directory. GPU launch remains separate and coordinated under shared flock.
