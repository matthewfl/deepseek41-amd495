#!/usr/bin/env python3
"""CPU-only range audit of captured DSpark context-projection inputs.

This reports storage-range risks, not complete drafter parity or FFN quality.
Run with the existing NumPy/ml_dtypes CPU reference environment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import ml_dtypes


def describe(values):
    flat=np.asarray(values,dtype=np.float32).reshape(-1)
    groups=flat.reshape(-1,32)
    maximum=np.max(np.abs(groups),axis=1)
    scale=maximum/np.float32(127)
    sums=np.sum(groups,axis=1,dtype=np.float32)
    with np.errstate(over="ignore",under="ignore",invalid="ignore"):
        half_scale=scale.astype(np.float16)
        half_sum=sums.astype(np.float16)
        half_values=flat.astype(np.float16)
        bf16_values=flat.astype(ml_dtypes.bfloat16)
    return {
        "elements":int(flat.size),"groups32":int(len(groups)),
        "nonfinite_elements":int(np.count_nonzero(~np.isfinite(flat))),
        "max_abs":float(np.max(np.abs(flat))),
        "rms":float(np.sqrt(np.mean(flat.astype(np.float64)**2))),
        "q8_1_max_scale":float(np.max(scale)),
        "q8_1_half_scale_overflow_groups":int(np.count_nonzero(~np.isfinite(half_scale))),
        "q8_1_half_scale_zero_from_nonzero_groups":int(np.count_nonzero((half_scale==0)&(maximum!=0))),
        "q8_1_max_abs_group_sum":float(np.max(np.abs(sums))),
        "q8_1_half_sum_overflow_groups":int(np.count_nonzero(~np.isfinite(half_sum))),
        "hypothetical_fp16_input_overflow_elements":int(np.count_nonzero(~np.isfinite(half_values))),
        "actual_bf16_input_overflow_elements":int(np.count_nonzero(~np.isfinite(bf16_values))),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    metadata=json.loads((args.capture/"metadata.json").read_text())
    rows=int(metadata["context_tokens"])
    width=int(metadata["target_layers"])*int(metadata["embedding_dim"])
    values=np.fromfile(args.capture/"features.f32",dtype=np.float32)
    if values.size!=rows*width or width%32:
        raise ValueError("capture geometry/32-value groups mismatch")
    values=values.reshape(rows,width)
    # Range estimate uses stable CPU arithmetic; it is not a bitwise emulator
    # of the backend's reduction order for the optional input RMS operation.
    inverse=1/np.sqrt(np.mean(values.astype(np.float64)**2,axis=1,keepdims=True)+1e-6)
    normalized=(values*inverse).astype(np.float32)
    result={
        "capture":str(args.capture.resolve()),"position":metadata["position"],
        "scope":"captured context features; these are not captured FFN inputs",
        "main_proj":"official F8_E4M3 preserved MXFP8; F32 GEMV <=8 columns, BF16 GEMM otherwise",
        "mxfp4_expert_uses_q8_1_sum_half":False,
        "range_thresholds":{"q8_1_scale_fp16_overflow_amax":8321040,
            "q8_1_sum_fp16_overflow_abs_sum":65520,
            "fp16_input_overflow_abs_value":65520},
        "input_rms_disabled":describe(values),"input_rms_enabled_cpu_estimate":describe(normalized),
    }
    encoded=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:args.output.write_text(encoded)
    else:print(encoded,end="")

if __name__=="__main__":main()
