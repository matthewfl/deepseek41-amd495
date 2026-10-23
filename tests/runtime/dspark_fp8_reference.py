#!/usr/bin/env python3
"""Independent CPU reference for official DSpark's BF16/UE8M0/E4M3FN QAT.

Uses ml_dtypes' independently implemented BF16/E4M3FN casts, not the GPU kernel
or its rounding helper. No model load or GPU initialization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import ml_dtypes


def reference(values):
    # Official kernel's tensor input dtype is BF16, internal arithmetic FP32.
    groups=values.astype(ml_dtypes.bfloat16).astype(np.float32).reshape(-1,32)
    maximum=np.maximum(np.max(np.abs(groups),axis=1),np.float32(1e-4))
    scaled=maximum*np.float32(1/448)
    bits=scaled.view(np.uint32)
    exponent=((bits>>23)&255).astype(np.int32)-127+((bits&0x7fffff)!=0)
    scales=((exponent+127).astype(np.uint32)<<23).view(np.float32)
    normalized=np.clip(groups/scales[:,None],np.float32(-448),np.float32(448))
    rounded=normalized.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    return (rounded*scales[:,None]).astype(ml_dtypes.bfloat16).astype(np.float32).reshape(values.shape)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    random=np.random.default_rng(1093)
    values=random.normal(size=(256,512)).astype(np.float32)
    values*=np.exp2(random.integers(-80,80,size=(values.size//32,1))).astype(np.float32).reshape(256,16).repeat(32,axis=1)
    cases=[]
    # Every representable positive FP8 interval midpoint, with fixed448 maximum
    # to force scale1; ±variants test RNE ties and subnormal/normal transitions.
    decoded=np.arange(127,dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    mids=(decoded[:-1]+decoded[1:])*np.float32(.5)
    for begin in range(0,len(mids),30):
        group=np.zeros(32,np.float32);part=mids[begin:begin+30]
        group[:len(part)]=part;group[-1]=448
        cases.extend([group,-group])
    # Absolute-scale floors, zeros, BF16 source ties, and exponent boundaries.
    for power in [-100,-32,-10,0,10,32,100]:
        group=np.resize(np.array([0.,-0.,2**-10,3*2**-10,1.0625,1.1875,1.3125,448.],np.float32),32)*np.float32(2.**power)
        cases.extend([group,-group])
    for peak in [0.,1e-8,1e-4,447.,448.,450.,896.]:
        group=np.full(32,np.float32(peak));group[:4]=[1.00390625,1.01171875,-1.00390625,-1.01171875]
        cases.append(group)
    edge=np.concatenate(cases);edge=np.pad(edge,(0,(-len(edge))%512)).reshape(-1,512)
    values=np.concatenate([edge,values]);expected=reference(values)
    (args.output/"input.f32").write_bytes(values.tobytes())
    (args.output/"expected.f32").write_bytes(expected.tobytes())
    result={"rows":len(values),"dimensions":512,"elements":values.size,"groups":values.size//32,
        "reference":"NumPy FP32 arithmetic + ml_dtypes independent BF16/E4M3FN casts",
        "ml_dtypes":ml_dtypes.__version__,"edge_rows":len(edge),"seed":1093,
        "input_sha256":hashlib.sha256(values.tobytes()).hexdigest(),
        "expected_sha256":hashlib.sha256(expected.tobytes()).hexdigest(),
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"reference.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

if __name__=="__main__":main()
