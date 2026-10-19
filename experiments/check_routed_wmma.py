"""Packed, routed matrix-core projection: component accuracy/throughput only."""
import ctypes
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_quantize import ExpertQuantizer
from ds41_vendor import vendor_linear

lib=ctypes.CDLL(str(Path('build/libds41_routed_wmma_probe.so').resolve()))
fn=lib.ds41_routed_wmma
fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*6+[ctypes.c_void_p]
fn.restype=ctypes.c_int
ops=NativeOps()
codec=ExpertQuantizer()
torch.manual_seed(4951017)
torch.set_num_threads(32)
records=[]
with torch.inference_mode():
    for bits,n,k,tokens,experts,topk,divisor in (
        (4,128,128,1,1,1,1),(4,256,128,33,8,2,2),
        (2,256,128,65,8,2,2),(4,2304,5120,1024,8,2,2),
        (2,2304,5120,1024,8,2,2),(4,5120,2304,1024,8,2,1)):
        selections=torch.rand(tokens,experts).topk(topk,dim=-1).indices
        flat=selections.flatten()
        order=flat.argsort(stable=True).to(torch.int32)
        counts=torch.bincount(flat,minlength=experts)
        bounds=torch.cat([torch.zeros(1,dtype=torch.int64),counts.cumsum(0)]).to(torch.int32)
        routes=len(flat)
        input_rows=routes//divisor
        x=torch.randn(input_rows,k,device='cuda',dtype=torch.bfloat16)*0.1
        q,s=ops.quantize(x)
        scale=torch.ldexp(torch.ones_like(s,dtype=torch.float32),s.int()-127)
        xq=(q.float().reshape(input_rows,k//32,32)*scale.unsqueeze(-1)).flatten(1).to(torch.bfloat16)
        packed=[];scales=[];expanded=[]
        for e in range(experts):
            if bits==4:
                w=torch.randint(0,256,(n,k//2),device='cuda',dtype=torch.uint8)
                ws=torch.randint(120,128,(n,k//32),device='cuda',dtype=torch.uint8)
                dense=ops.expand_fp4_bf16(w,ws,max_bytes=2*n*k+4)
                assert dense is not None
            else:
                w=torch.randint(0,256,(n,k//32,10),dtype=torch.uint8)
                meta=torch.randint(25,65,(n,k//32,2),dtype=torch.uint8)
                meta|=torch.randint(0,2,meta.shape,dtype=torch.uint8)*128
                w[...,8:]=meta
                dense=codec.decode(w).cuda().to(torch.bfloat16)
                w=w.cuda();ws=None
            packed.append(w);scales.append(ws);expanded.append(dense)
        expected=torch.empty((routes,n),device='cuda',dtype=torch.bfloat16)
        for e in range(experts):
            rows=order[int(bounds[e]):int(bounds[e+1])].long().cuda()
            if len(rows):expected[rows]=vendor_linear(xq[rows//divisor],expanded[e])
        wp=torch.tensor([w.data_ptr() if counts[e] else 0 for e,w in enumerate(packed)],device='cuda',dtype=torch.int64)
        sp=torch.tensor([w.data_ptr() if w is not None and counts[e] else 0 for e,w in enumerate(scales)],device='cuda',dtype=torch.int64)
        gpu_bounds=bounds.cuda();gpu_order=order.cuda()
        for bn in (64,128):
            tiles=torch.tensor([(e,r) for e in range(experts) for r in range(int(bounds[e]),int(bounds[e+1]),bn)],dtype=torch.int32,device='cuda')
            output=torch.empty_like(expected)
            def run():
                status=fn(wp.data_ptr(),sp.data_ptr(),xq.data_ptr(),tiles.data_ptr(),gpu_bounds.data_ptr(),gpu_order.data_ptr(),output.data_ptr(),n,k,len(tiles),divisor,bits,bn,torch.cuda.current_stream().cuda_stream)
                if status:raise RuntimeError(status)
                return output
            actual=run()
            torch.cuda.synchronize()
            delta=actual.float()-expected.float()
            nmse=float(delta.square().sum()/expected.float().square().sum().clamp_min(1e-30))
            record=dict(bits=bits,n=n,k=k,tokens=tokens,experts=experts,topk=topk,input_divisor=divisor,bn=bn,tiles=len(tiles),nmse=nmse,different=int((actual!=expected).sum()),finite=bool(torch.isfinite(actual).all()))
            print(json.dumps(record),flush=True)
            assert record['finite'] and nmse<1e-5
            timings=[]
            for _ in range(3):
                torch.cuda.synchronize();start=time.monotonic()
                for repeat in range(5):run()
                torch.cuda.synchronize();timings.append((time.monotonic()-start)/5)
            record['seconds']=statistics.median(timings)
            records.append(record)
            Path('records/routed-wmma-probe.json').write_text(json.dumps(dict(scope='packed routed projection only; BF16 vendor oracle; no full-model performance/quality claim',records=records),indent=2)+'\n')
