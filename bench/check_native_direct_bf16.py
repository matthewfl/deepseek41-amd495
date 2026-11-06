#!/usr/bin/env python3
"""CPU-only exhaustive native E2M1/E8M0 exponent-folding gate; no HIP."""
import json, struct, collections

def bits(x):
    try: return struct.unpack('<I', struct.pack('<f', x))[0]
    except OverflowError: return 0xff800000 if x < 0 else 0x7f800000

def value(u): return struct.unpack('<f', struct.pack('<I', u))[0]
def canonical(c,e):
    scale=value(0x7fc00000 if e==255 else e<<23 if e else 0x00400000)
    level=(0.,.5,1.,1.5,2.,3.,4.,6.)[c&7]
    u=bits(scale * (-level if c&8 else level))
    return ((u + 0x7fff + ((u>>16)&1)) & 0xffffffff)>>16, u

def direct(c,e):
    if not 2<=e<=252: return canonical(c,e)[0]
    m=c&7
    magnitude=0 if m==0 else ((e + (-1 if m==1 else (m>>1)-1))<<7) | ((m&1)<<6 if m>=2 else 0)
    return magnitude | ((c&8)<<12)

counts=collections.Counter()
for e in range(256):
    for c in range(16):
        expected,u=canonical(c,e)
        actual=direct(c,e)
        assert actual==expected,(c,e,hex(expected),hex(actual))
        counts['cases']+=1
        counts['direct_cases' if 2<=e<=252 else 'canonical_fallback_cases']+=1
        counts['f32_subnormal']+=0<(u&0x7fffffff)<0x00800000
        counts['negative_zero']+=u==0x80000000
        counts['nan']+=(u&0x7fffffff)>0x7f800000
        counts['infinity']+=(u&0x7fffffff)==0x7f800000
print(json.dumps({'pass':True,'counts':dict(counts),'scope':'CPU IEEE F32 multiply plus exact q4x_f2bf unsigned rounding formula; exceptional exponents use canonical arithmetic, not a new NaN rule; no GPU/compiler equivalence claim'},indent=2))
