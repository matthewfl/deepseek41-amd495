import pathlib,struct,json,numpy as np
import sys
p=pathlib.Path(sys.argv[1])
f=[open(p/f'{x}-attention.bin','rb') for x in ('baseline','candidate')];out=[]
while h:=f[0].read(48):
 a=struct.unpack('6Q',h);b=struct.unpack('6Q',f[1].read(48));assert a[:5]==b[:5]
 ss=rr=0.;ma=0.;exact=True
 for start in range(0,a[4],262144):
  n=min(262144,a[4]-start);x=np.frombuffer(f[0].read(n*4),np.float32).astype(np.float64);y=np.frombuffer(f[1].read(n*4),np.float32).astype(np.float64);assert np.isfinite(x).all() and np.isfinite(y).all();d=x-y;ss+=float(d@d);rr+=float(x@x);ma=max(ma,float(abs(d).max()));exact &= bool(np.array_equal(x,y))
 out.append(dict(layer=a[1],position=a[2],rows=a[3],elements=a[4],baseline_launches=a[5],candidate_launches=b[5],nmse=ss/max(rr,1e-30),maxabs=ma,exact=exact))
assert not f[1].read(1)
(p/'attention-comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
