"""Live startup wiring: focused capture and error-ranked upward-only policy."""

import json
import time
import httpx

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
assert backend["native_linear_kernel"] == "fp4_integer_fp8_tiled", backend
assert backend["native_promotions"]["quality_ranked"], backend
assert backend["native_promotions"]["direction"] == "native_only", backend
assert backend["native_promotions"]["staged"] == 0, backend
assert backend["samples"]["calibration_focus"], backend
assert 0 < len(backend["samples"]["focus_targets"]) <= 40, backend
assert backend["sample_transactions"]["charged_bytes"] == 0, backend
print(
    json.dumps(
        dict(
            status="PASS",
            completion=completion,
            metrics=metrics,
            scope="Actual manual HTTP initialization and one short MTP request, focused capture and native-only policy wiring. No compact versions active, so no actual promotion or model quality approval.",
        ),
        indent=2,
    )
)
