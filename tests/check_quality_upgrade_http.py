"""Live startup wiring: focused capture and error-ranked upward-only policy."""

import json
import argparse
import time
import httpx

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--expect-local-refinements", action="store_true")
parser.add_argument("--expect-initial-tiers", action="store_true")
parser.add_argument(
    "--expect-native-kernel",
    choices=("fp4_integer_fp8_tiled", "fp4_integer_fp8_vector"),
    default="fp4_integer_fp8_tiled",
)
args = parser.parse_args()
base = "http://127.0.0.1:18041"
deadline = time.monotonic() + 180
while True:
    try:
        if httpx.get(base + "/ready").status_code == 200:
            break
    except httpx.TransportError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("server readiness")
    time.sleep(0.25)
response = httpx.post(
    base + "/v1/completions",
    json=dict(
        model="ds41-adaptive",
        prompt="The capital of France is",
        max_tokens=3,
        temperature=0,
    ),
    timeout=120,
)
response.raise_for_status()
completion = response.json()
assert completion["choices"][0]["text"] == " Paris.", completion
for _ in range(40):
    metrics = httpx.get(base + "/metrics").json()
    if metrics["admitted"] == 0:
        break
    time.sleep(0.1)
assert metrics["admitted"] == 0, metrics
backend = metrics["backend"]
assert backend["native_linear_kernel"] == args.expect_native_kernel, backend
if args.expect_native_kernel == "fp4_integer_fp8_vector":
    assert backend["native_operators"]["dense"]["fp8_vector_calls"] > 0, backend
assert backend["native_promotions"]["quality_ranked"], backend
assert backend["native_promotions"]["direction"] == "native_only", backend
assert backend["native_promotions"]["staged"] == 0, backend
assert backend["samples"]["calibration_focus"], backend
assert 0 < len(backend["samples"]["focus_targets"]) <= 40, backend
assert backend["sample_transactions"]["charged_bytes"] == 0, backend
if args.expect_local_refinements:
    refinements = backend["local_refinements"]
    assert refinements["direction"] == "same_codec_compact_refinement", backend
    assert refinements["staged"] == 0 and refinements["stage_errors"] == 0, backend
    assert backend["precision_epoch"] == 0, backend
    assert backend["precision_transitions"]["pending"] == 0, backend
    assert backend["precision_transitions"]["published"] == 0, backend
else:
    assert "local_refinements" not in backend, backend
if args.expect_initial_tiers:
    initial = backend["local_initial_tiers"]
    assert initial["direction"] == "native_to_locally_eligible_compact", backend
    assert initial["min_residence_seconds"] == 60, backend
    assert backend["native_promotions"]["min_residence_seconds"] == 60, backend
    assert initial["staged"] == 0 and initial["stage_errors"] == 0, backend
    assert initial["pending_nominations"] == 0, backend
else:
    assert "local_initial_tiers" not in backend, backend
print(
    json.dumps(
        dict(
            status="PASS",
            completion=completion,
            expected_local_refinements=args.expect_local_refinements,
            expected_initial_tiers=args.expect_initial_tiers,
            expected_native_kernel=args.expect_native_kernel,
            metrics=metrics,
            scope="Actual manual HTTP initialization and one short MTP request, focused capture and native-only policy wiring. No compact versions active, so no actual promotion or model quality approval.",
        ),
        indent=2,
    )
)
