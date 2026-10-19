"""Leave-one-topic-out static resident coverage; never labels this cache hit rate."""

import argparse
import json
from pathlib import Path
from ds41_locality import resident_coverage, validate_pilot

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("capture", type=Path)
a = p.parse_args()
data = validate_pilot(json.loads(a.capture.read_text()))
cases = data["cases"]
rows = []
for heldout in cases:
    training = [case["request_hash"] for case in cases if case is not heldout]
    for phase in ("prefill", "decode"):
        rows.append(
            dict(
                heldout_topic=heldout["topic"],
                training_topics=[c["topic"] for c in cases if c is not heldout],
                phase=phase,
                curve=resident_coverage(
                    data["routes"],
                    training,
                    [heldout["request_hash"]],
                    [gib << 30 for gib in (8, 16, 32, 64, 96)],
                    expert_bytes=data["main_expert_bytes"],
                    phase=phase,
                ),
            )
        )
within = []
for case in cases:
    within.append(
        dict(
            topic=case["topic"],
            curve=resident_coverage(
                data["routes"],
                [case["request_hash"]],
                [case["request_hash"]],
                [gib << 30 for gib in (8, 16, 32, 64, 96)],
                expert_bytes=data["main_expert_bytes"],
                training_phase="prefill",
                evaluation_phase="decode",
            ),
        )
    )
print(
    json.dumps(
        dict(
            source_identity=data["source_identity"],
            rows=rows,
            within_request_prefill_to_decode=within,
            expert_bytes=data["main_expert_bytes"],
            scope="Three-topic synthetic pilot. Static training-selected expert sets versus held-out logical selections; oracle curve fits held-out data and is optimistic, not a deployable policy. Not physical cache hit rate, NVMe cost, quality or TPS.",
        ),
        indent=2,
    )
)
