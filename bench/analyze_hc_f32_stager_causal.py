import numpy as np,pathlib,json,hashlib
p=pathlib.Path('/home/llm-server/.cache/ds41-runs/hc-f32-stager-causal-v1');d=p/'causal'
def metrics(a,b):
 ss=ee=0.;ma=rm=0.;diff=0
 for k in range(0,len(a),1048576):
  x=np.asarray(a[k:k+1048576],dtype=np.float64);y=np.asarray(b[k:k+1048576],dtype=np.float64);e=y-x;ss+=float(x@x);ee+=float(e@e);ma=max(ma,float(abs(e).max()));rm=max(rm,float(abs(x).max()));diff+=int(np.count_nonzero(e))
 return dict(nmse=ee/ss if ss else ee,maxabs=ma,refmax=rm,different=diff,elements=len(a))
def load(f):return np.memmap(f,dtype=np.float32,mode='r')
r={'scope':'same older HC DSO bank; diagnostic only; thresholds unchanged','comparisons':{}}
for a in sorted(d.glob('arm0-*.f32')):
 b=d/a.name.replace('arm0-','arm1-');
 if b.exists():r['comparisons'][a.name[5:]]=metrics(load(a),load(b))
a=np.memmap(p/'references/0-900-0-0.bin',dtype=np.float32,mode='r',shape=(2048*20480,));b=load(d/'arm1-finish-canonicalR.f32');r['comparisons']['finished-canonicalR']=metrics(a,b)
w=np.fromfile('/home/llm-server/.cache/ds41-runs/hc-f32-lt-current/hc_attn_fn.weight',dtype=np.float32).reshape(24,20480).astype(np.float64)
r['fp64']={}
for role in ['attn','ffn']:
 for arm in [0,1]:
  x=load(d/f'arm{arm}-{role}-input.f32').reshape(2048,20480);m=load(d/f'arm{arm}-{role}-mix.f32').reshape(2048,24);ids=np.arange(0,2048,32);xx=np.asarray(x[ids],dtype=np.float64);gold=(xx@w.T)/np.sqrt(np.mean(xx*xx,axis=1)+1e-6)[:,None];r['fp64'][f'{role}-arm{arm}']=metrics(gold.ravel(),m[ids].ravel())
r['input_hashes']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(d.glob('*.f32'))}
(p/'causal-analysis.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2)[:10000])
