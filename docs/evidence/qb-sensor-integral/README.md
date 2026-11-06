# Dense Q_B low-range firmware-read integral

One fixed host-only extraction and one bounded GPU capture; no GEMM/device-code
change, tuning, profiling or power change. Original session38060 exited0; GDB
inferior exited normally. All qualification, low-range, recovery and sensitivity
gates pass. This measures a **filtered firmware read metric**, not exact
production DDR bytes or combined read+write bandwidth.

## Same qualified operation

The host source extracts Q_B's already-qualified operation/data/oracle from
`qb-selector-gu-coexec-v2/fixture.inc` (parent GPU qualification83126). No GU or
custom GPU kernels remain. The compiler is HIP Clang **host-only**; the executable
has no HIP/offload image section. The initial plain g++ attempt failed because
hip_bfloat16 host conversion operators require HIP Clang; that compiler-only
repair precedes the single GPU run and preserves build.log/build-hostonly.log.
No numerical retry occurred.

Exact operation: hipblasGemmEx TN, M32768×N2048×K1280, BF16 weights/input/output,
F32 accumulation, alpha1/beta0, same deterministic synthetic operands. Weights
83,886,080B; input5,242,880B; output134,217,728B. The same full67,108,864-word
output is bit-exact before and after measurement, all outputs finite/nonzero,
64 independent FP64 dots have maxabs0.000233139144257, and entire weights/input
remain byte-identical. Binary/source and HIP/hipBLAS/rocBLAS/hipBLASLt plus all
installed gfx1151 rocBLAS codeobjects are SHA-pinned before and after. No extra
kernel-symbol trace was run: this capture establishes the same API/dtypes/shape
and pinned vendor implementation, not a fresh dispatch-symbol observation.

## Packet protocol and accepted signal range

After the oracle, six seconds of idle precede eight packets. Each packet is ten
unchanged Q_B GEMMs on the same stream/owners; starts are two seconds apart.
Six seconds of idle follow the last packet, retaining the full response tail.
HIP events bracket the complete ten-GEMM packet; no sleeps occur inside it.
Total process wall26.896s. Full264-byte firmware records are sampled every50ms,
with the documented1,000,000us filter field retained. Rawread>=60,000 would kill
the bounded process group and make the integral unusable; it never occurred.

The nominal128×128 output-tile input census is2.684GB/GEMM, or26.844GB/packet;
this is a **logical repeated tile-read proxy**, not predicted DRAM. It provided
only a low-range packet-size planning check. The first two-second packet response
peaked at raw2009; full response peaked2233, comfortably below60,000.

The previously completed known-byte low-range pulse gate is reused, not rerun.
Its source/passed receipt is pinned. No modular unwrap, saturation correction or
high-range extrapolation is applied.

## Result and predeclared gates

| Metric | Result |
|---|---:|
| Eight packet GPU times | 70.102,69.023,76.163,69.449,74.997,74.397,67.815,71.743ms |
| Mean per GEMM / median | 7.17111 /7.09225ms |
| Per-GEMM useful compute proxy | 23.96TF/s |
| Full-response raw integral | 19.66428GB |
| Midpoint-background-subtracted integral | 11.64966GB |
| Net firmware-read per ten-GEMM packet | 1.45621GB |
| Net firmware-read per GEMM | **145.621MB** |
| Observed-background+edge range per GEMM | **101.792–169.501MB** |

The last3s pre-window median is422MB/s (363–568,MAD31); final2s post-window
median376.5 (310–427). The45.5MB/s difference passes the original recovery rule
`<=max(100MB/s,3*preMAD,25%*preMedian)`. The complete20.07418s response integral
uses399.25MB/s midpoint background. Largest sample gap53.209ms gives118.817MB
one-edge allowance over the entire response. The lower observed background/
edge estimate remains positive. 100/200ms decimation changes raw integral
−40.386/+48.994MB, at most0.4206% of net. These pass the additional predeclared
75ms gap and10%-of-net decimation gates. See integral-analysis.json for every
value and the underlying limitations.

The average estimated read bytes divided by mean GPU-event duration is20.31GB/s
(14.19–23.64GB/s using the observed byte range). This is an **event-normalized
integral proxy**, not a sampled instantaneous GPU peak. Firmware response spans
idle gaps and a filtered tail. Writes are unmeasured here; no combined DDR
bandwidth/utilization is reported.

## Interpretation

The nominal2.684GB tile-read proxy is about18.4times the145.6MB firmware-read
estimate. Repeated tile loads therefore must not be labelled external memory
traffic. This result does **not support a dense Q_B read-bandwidth-saturation
explanation** for the earlier logical246.9GB/s stage census. It is consistent
with substantial cache/reuse and with delivery/issue/compute limits elsewhere.
It does not distinguish those alternatives, rule out all memory bottlenecks,
or prove that total DDR read+write traffic is below its physical roof.

This is a synthetic, cache-reusing, spaced steady-owner experiment. It excludes
MXFP8 weight decode, F32/BF16 input conversion/output restoration, other model
operations and real serving's cache/adaptive history. It is not a new serving
TPS result or exact production read-byte measurement. Quiet-window extrema,
one-sample edge allowance and decimation are sensitivity checks, not rigorous
bounds on unseen drift, intersample excursions, coherence traffic or firmware
scope/nonlinearity.

Reproduce: `bench/prepare_qb_sensor_integral.py` (host-only compile),
`bench/run_qb_sensor_integral.py` (single bounded capture), and
`bench/analyze_qb_sensor_integral.py ARTIFACT` (CPU-only). Existing artifact:
`~/.cache/ds41-runs/qb-sensor-integral-v1`. Raw264B samples, original GDB log,
source/API/vendor pins and all integral receipts are retained here.
