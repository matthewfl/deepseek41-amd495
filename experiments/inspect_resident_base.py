"""Inspect calibrated compact release metadata without loading model weights."""

import json
import math
from pathlib import Path
from ds41_compact_gguf import CompactHeader, MODEL

if __name__ == "__main__":
    header = CompactHeader()
    try:
        experts = {k: v for k, v in header.tensors.items() if "_exps.weight" in k}
        kinds = {}
        packed = 0
        for value in experts.values():
            kind = str(value["type"])
            kinds[kind] = kinds.get(kind, 0) + 1
            if value["type"] in (106, 107):
                packed += math.prod(value["shape"]) // 32 * 10
        report = dict(
            path=str(MODEL),
            file_bytes=header.size,
            data_start=header.data_start,
            metadata=header.metadata,
            expert_types=kinds,
            fp2_expert_payload_bytes=packed,
            tensors=experts,
        )
        Path("records/calibrated-resident-base-header.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            json.dumps({k: v for k, v in report.items() if k != "tensors"}), flush=True
        )
    finally:
        header.close()
