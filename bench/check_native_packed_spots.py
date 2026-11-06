#!/usr/bin/env python3
"""Independent FP64 native GU spots from deterministic input and canonical payloads."""
import argparse,json,pathlib,numpy as np
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);a=p.parse_args();d=a.artifact;payload=pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads'
def bf(x):
 z=np.asarray(x,dtype=np.float32);u=z.view(np.uint32);return ((u+np.uint32(0x7fff)+((u>>16)&1))>>16).astype(np.uint16)
def value(u):return (np.asarray(u,dtype=np.uint32)<<16).view(np.float32)
rng=np.random.RandomState(495);rng.randint(0,1<<32,size=9953280,dtype=np.uint32);x=(rng.randint(0,1<<32,size=5120,dtype=np.uint32)%2001).astype(np.int32)-1000;x=(x.astype(np.float32)*np.float32(.0005));x=value(bf(x))
# Exact finite E4M3 table; input data here never reaches special values.
code=np.arange(127,dtype=np.uint32);e=code>>3;m=code&7;table=np.where(e==0,m.astype(np.float32)/512,(1+m.astype(np.float32)/8)*np.exp2(e.astype(np.int32)-7)).astype(np.float32)
y=np.empty_like(x)
for start in range(0,5120,32):
 v=x[start:start+32];maximum=np.maximum(np.abs(v).max(),np.float32(1e-4));bits=np.asarray(maximum*np.float32(1/448),dtype=np.float32).view(np.uint32);exponent=int(bits>>23)+int((bits&0x7fffff)!=0);scale=np.asarray(exponent<<23,dtype=np.uint32).view(np.float32);q=np.abs(v/scale);dist=np.abs(q[:,None]-table);ix=dist.argmin(axis=1)
 for j in range(32):
  ties=np.flatnonzero(dist[j]==dist[j,ix[j]])
  if len(ties)>1:ix[j]=next(k for k in ties if k%2==0)
 y[start:start+32]=value(bf(table[ix]*np.where(np.signbit(v),-1,1).astype(np.float32)*scale))
levels=np.array([0,.5,1,1.5,2,3,4,6],dtype=np.float32)
def weight(slot,row):
 raw=np.memmap(payload/f'expert-0-{slot}.bin',dtype=np.uint8,mode='r',shape=(2304,2560))[row];sc=np.memmap(payload/f'expert-0-{slot+3}.bin',dtype=np.uint8,mode='r',shape=(2304,160))[row];codes=np.empty(5120,dtype=np.uint8);codes[::2]=raw&15;codes[1::2]=raw>>4;ex=np.repeat(sc.astype(np.uint32),32);scale=np.where(ex==255,np.uint32(0x7fc00000),np.where(ex!=0,ex<<23,np.uint32(0x00400000))).astype(np.uint32).view(np.float32);return value(bf(levels[codes&7]*np.where(codes&8,-1,1).astype(np.float32)*scale))
# Each scenario has the same original route0 expert0/token0/routing1/21.
# The dump is three complete N*R6*H2304 BF16 hidden matrices; token0 offset independent of N.
h=np.memmap(d/'hidden.bin',dtype=np.uint16,mode='r');rows=[]
for m in np.linspace(0,2303,64,dtype=int).tolist():
 g=float(np.dot(weight(0,m).astype(np.float64),y.astype(np.float64)));u=float(np.dot(weight(1,m).astype(np.float64),y.astype(np.float64)));gb=float(value(bf(g)));ub=float(value(bf(u)));gate=np.float32(min(gb,10));up=np.float32(min(max(ub,-10),10));v=np.float32(np.float32(gate/np.float32(1+np.exp(np.float32(-gate))))*up)*np.float32(1/21);expected=float(value(bf(v)));actual=float(value(h[m]));rows.append({'m':m,'gate_FP64':g,'up_FP64':u,'reference_BF16hidden':expected,'actual_BF16hidden':actual,'abs_error':abs(actual-expected)})
err=sum((r['actual_BF16hidden']-r['reference_BF16hidden'])**2 for r in rows);energy=sum(r['reference_BF16hidden']**2 for r in rows);out={'scope':'64 nativeGU hidden spots, token0 route0 scenario0. FP64 dots over canonical BF16 decoded weights and exact FP8/BF16 input policy; CPU recurrence/reduction is NOT bit-identical GPU WMMA. Full baseline/candidate output hashes are separate exact gate.','rows':rows,'NMSE':err/max(energy,1e-30),'maxabs':max(r['abs_error']for r in rows)};assert out['NMSE']<1e-4,out;(d/'FP64-spots.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='rows'},indent=2))
