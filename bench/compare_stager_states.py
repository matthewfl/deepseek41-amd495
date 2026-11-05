import pathlib,struct,json,numpy as np
import sys
p=pathlib.Path(sys.argv[1]);f=[open(p/f'{x}-states.bin','rb') for x in ('baseline','candidate')];out=[]
def pair(n):
 a=f[0].read(n);b=f[1].read(n);assert len(a)==len(b)==n;return a,b
while h:=f[0].read(8):
 h2=f[1].read(8);assert h==h2;n=struct.unpack('Q',h)[0];a,b=pair(n*4+512);assert a==b
 a,b=pair(8);assert a==b;nv=struct.unpack('Q',a)[0];vals=[]
 for i in range(nv):
  a,b=pair(8);assert a==b;n=struct.unpack('Q',a)[0];ss=rr=0.;ma=0.;eq=True
  for start in range(0,n,262144):
   a,b=pair(min(262144,n-start)*4);x=np.frombuffer(a,np.float32).astype('d');y=np.frombuffer(b,np.float32).astype('d');assert np.isfinite(x).all() and np.isfinite(y).all();d=x-y;ss+=float(d@d);rr+=float(x@x);ma=max(ma,float(abs(d).max(initial=0)));eq &= a==b
  vals.append(dict(index=i,elements=n,exact=eq,nmse=ss/max(rr,1e-30),maxabs=ma))
 out.append(dict(counts_and_engram_exact=True,values=vals))
assert not f[1].read(1);(p/'state-comparison.json').write_text(json.dumps(out,indent=2)+'\n');print('records',len(out),'max_nmse',max(v['nmse'] for r in out for v in r['values']),'maxabs',max(v['maxabs'] for r in out for v in r['values']))
