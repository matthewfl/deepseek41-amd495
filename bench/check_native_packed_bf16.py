#!/usr/bin/env python3
"""Independent CPU byte-permute proof, no device compilation."""
import json, contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from check_native_direct_bf16 import canonical

def perm(high,low,selector):
    # AMD perm selects each result byte from concatenated low then high bytes.
    source=low.to_bytes(4,'little')+high.to_bytes(4,'little')
    return int.from_bytes(bytes(source[(selector>>(8*i))&7] for i in range(4)),'little')
def pair(p,e):
    if not 2<=e<=252:return canonical(p&15,e)[0]|canonical(p>>4,e)[0]<<16
    # Tables formed from shared exponent. No canonical decode is used here.
    z=0;half=(e-1)<<7;one=e<<7;onehalf=one|64
    two=(e+1)<<7;three=two|64;four=(e+2)<<7;six=four|64
    t0=z|(half<<16);t1=one|(onehalf<<16);t2=two|(three<<16);t3=four|(six<<16)
    lo=p&3;hi=(p>>4)&3
    sel=(2*lo)|((2*lo+1)<<8)|((2*hi)<<16)|((2*hi+1)<<24)
    a=perm(t1,t0,sel);b=perm(t3,t2,sel)
    mask=(0xffff if p&4 else 0)|(0xffff0000 if p&64 else 0)
    signs=((p&8)<<12)|((p&128)<<24)
    return ((a&~mask)|(b&mask))^signs
n=0
for e in range(256):
 for p in range(256):
  expected=canonical(p&15,e)[0]|canonical(p>>4,e)[0]<<16
  assert pair(p,e)==expected,(p,e,hex(pair(p,e)),hex(expected))
  n+=1
print(json.dumps({'pass':True,'pairs':n,'normal_pairs':251*256,'canonical_fallback_pairs':5*256,'scope':'CPU byte-array permute oracle and canonical F32 multiply/RNE; no GPU instruction/resource proof'},indent=2))
