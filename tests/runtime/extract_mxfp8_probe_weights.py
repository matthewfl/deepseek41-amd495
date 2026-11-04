#!/usr/bin/env python3
"""Extract four native MXFP8 matrices for the bounded backend fixture; no GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime/deps/llama.cpp/gguf-py"))
from gguf import GGUFReader

ROLES = {
    "attn_q_b": (1280, 32768),
    "attn_output_b": (8192, 5120),
    "ffn_down_shexp": (2304, 5120),
    "engram_kv": (6144, 25600),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reader = GGUFReader(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    extracted = {}
    for tensor in reader.tensors:
        if tensor.tensor_type.name != "MXFP8":
            continue
        for name, shape in ROLES.items():
            if name in extracted or not tensor.name.endswith("." + name + ".weight"):
                continue
            if tuple(map(int, tensor.shape)) != shape:
                continue
            # Preserve native scale/code bytes exactly. The GPU fixture also
            # scans numerical admissibility before evaluating this payload.
            payload = tensor.data.view("uint8").reshape(-1)
            target = args.output / (name + ".bin")
            payload.tofile(target)
            extracted[name] = {
                "tensor": tensor.name, "shape": shape, "bytes": int(tensor.n_bytes),
                "sha256": hashlib.sha256(memoryview(payload)).hexdigest(),
                "path": str(target.resolve()),
            }
    missing = ROLES.keys() - extracted.keys()
    if missing:
        raise SystemExit("Missing supported MXFP8 tensors: " + ", ".join(sorted(missing)))
    receipt = {"model": str(args.model.resolve()), "probes": extracted}
    (args.output / "payloads.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
