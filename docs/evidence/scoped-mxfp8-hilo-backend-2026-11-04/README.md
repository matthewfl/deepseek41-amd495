# Default-off scoped q12 MXFP8 HILO backend candidate

The ordinary backend remains unchanged unless a trusted typed constructor sets
MUL_MAT op_params[12]=0x48494c4f and op_params[13]=a measured projection role.
No constructor installs this marker in this commit. No environment enable flag,
CUDA receipt registry, expanded weight cache, q8 admission, grouped-A admission,
or model-quality claim is introduced.

`ggml-ds41-mxfp8-hilo.h` supplies the C-safe role/shape/scratch contract. Only
plain contiguous MXFP8 weights/F32 activations/F32 output at exactly twelve rows
are accepted on gfx1151. Roles are q_b(1280x32768), output_b(8192x5120),
shared_down(2304x5120), Engram(6144x25600). Both metadata support and pool sizing
reject malformed explicit requests. Materialized weights must use the local
backend buffer type; split weights are not supported.

Admission is a separate trusted C++ boundary: scan the exact CPU upload payload
with `mxfp8_hilo_payload_admissible`, then hold an immutable receipt binding
that payload/upload to the tensor, owner, device data, byte span and shape.
The caller installs a marker only after matching this receipt. The backend
validates structural parameters; it cannot authenticate that receipt. The
root-owned loader/receipt roster and model-logits quality gate are subsequent
work. The scan rejects unsafe scale/code pairs, non-BF16-exact values and
nonzero BF16 subnormals. A CPU test independently exhausts all 65,536 scale/code
pairs using FP64 physical decode and BF16 bit alignment.

The existing 64K staged MMB engine has an optional compile-time residual input
path, disabled for existing instantiations. The candidate decodes native MXFP8
weights into shared BF16 tiles once and computes high/low BF16 activation
products with independent F32 accumulators, then adds them. The F32-to-high/low
input split runs on the same stream. One pool allocation contains both input
planes: `4 * 12 * K` bytes; no retained owner or expanded weight allocation.

## Actual production-backend validation

Private production `mmb.cu.o` and `ggml-cuda.cu.o` were built with configured
server flags and interposed in a standalone executable. Installed libraries and
main worktree were untouched. Real prepared GGUF payloads are those extracted
and hashed by the preceding `real-mxfp8-mmb-2026-11-04` evidence. Activations are
random F32, seed14071. Each graph evaluates the tagged q12 candidate and three
untagged native q4 reference operators. All output elements are compared;
FP64 independently decodes 17 output rows for every token.

| role | full native NMSE | FP64 sample NMSE | native FP64 NMSE | exact scratch/pool largest B |
|---|---:|---:|---:|---:|
| q_b | 4.813e-12 | 5.641e-12 | 2.048e-14 | 61440 |
| output_b | 7.618e-12 | 5.933e-12 | 7.667e-14 | 393216 |
| shared_down | 4.738e-12 | 5.495e-12 | 2.775e-14 | 110592 |
| Engram | 7.061e-12 | 7.272e-12 | 6.656e-14 | 294912 |

Six malformed requests (tag, role, grouped operation, q8, weight dimensions,
strided input) are rejected by actual backend supports_op and graph pool proof.
The maintained script completed all four cases under the shared GPU lock in
less than one second of GPU fixture runtime after compilation. This is not
bitwise F32 arithmetic; model-level logits/quality validation is required.

Prior real-weight timings (whole input conversion plus engine, same geometries)
from the separate component investigation were: q12 warm/cold gains1.369/1.510x q_b,
1.230/1.707x output_b,1.312/1.369x shared_down,1.338/1.398x Engram.
No additional timing tuning was performed for this backend integration.

## Reproduction

CPU:

```sh
c++ -O2 -std=c++20 -Iruntime/src -Iruntime/deps/llama.cpp/ggml/src tests/runtime/check_mxfp8_hilo_admission.cpp -o /tmp/check-hilo-admission
/tmp/check-hilo-admission
```

Actual backend, no full model load (script builds private objects and acquires
`~/.cache/ds41-gpu.lock` before the bounded GPU cases):

```sh
python3 tests/runtime/run_mxfp8_hilo_backend.py --build /home/llm-server/ds41-adaptive-runtime/build/server --payload-dir /home/llm-server/.cache/ds41-runs/real-mxfp8-mmb --output /home/llm-server/.cache/ds41-runs/hilo-backend-maintained
```

To extract the four fixture payloads directly from the prepared model:

```sh
python3 tests/runtime/extract_mxfp8_probe_weights.py --model /path/to/prepared/model.gguf --output /path/to/probe-payloads
```

This copies native bytes and records source tensor names and SHA256 hashes.
Use that directory as `--payload-dir` above. Extraction reads four matrices,
not the expert weights; the backend fixture checks their numerical admission.
