# Completed current-build four-stream 128K profile

Launcher49353 and controller25279 both exited0; native365447 exited normally. Four independent131072-token prompts yielded524288 fresh tokens, zero cached tokens, in1350.421419s:388.240287 aggregate TPS. No expert demand waits/missing groups or server swap. Snapshot preserves capacity401408/four slots/chunk2048 and balanced power. This is an instrumented updated baseline, not a causal A/B with historical401.849 unprofiled TPS.

Main analysis18057 and disk-backed band analysis86359 both completed0. Whole GPU interval union1155.205112s, outside union195.216307s; interval presence is not device utilization or removable CPU overhead. Host/phase/band closure is exact, one marker thread, no overlapping leaf scopes and no boundary-crossing kernels. Raw SDK CSVs remain in the source artifact directory; compact analyses and integrity/HTTP receipts are retained here. Goal1000TPS is unverified.
