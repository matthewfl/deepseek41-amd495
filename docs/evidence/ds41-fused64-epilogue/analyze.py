#!/usr/bin/env python3
import pathlib,re,json,statistics,hashlib,shutil
root=pathlib.Path('/home/llm-server/.cache/ds41-runs/ds41-fused64-epilogue');out=pathlib.Path(__file__).resolve().parent
receipt={'scope':'Model-free actualGGML; old fused consumer plus separate inverseRoPE versus fused output-store epilogue. No serving claim.','runs':{},'byte_comparisons':[]}
for p in sorted(root.glob('operator-*')):
 s=(p/'gdb.log').read_text();assert 'exited normally' in s and 'PASS optin fused64' in s,p
 d=out/p.name;d.mkdir(exist_ok=True)
 for name in ['gdb.log','compile.log','command.json']:shutil.copyfile(p/name,d/name)
 values=[float(x)for x in re.findall(r'TIMING .*?fused1 HIP_ms([0-9.]+)',s)]
 receipt['runs'][p.name]={'median_HIP_ms':statistics.median(values),'samples_HIP_ms':values,'capture_summary':re.findall(r'\[cuda-eager-replay-summary\].*',s),'normal_exit':True}
for t in ['1024','2048-inverse']:
 a=root/('operator-'+t+'-baseline');b=root/('operator-'+t+'-candidate');n=0;hashes={}
 for p in sorted(a.glob('output*.bin')):
  h=hashlib.sha256()
  with p.open('rb')as f,(b/p.name).open('rb')as g:
   while x:=f.read(8<<20):assert x==g.read(len(x)),p;h.update(x);n+=len(x)
  hashes[p.name]=h.hexdigest()
 receipt['byte_comparisons'].append({'case':t,'arrays':len(hashes),'bytes':n,'bitexact':True,'sha256':hashes})
base=[];new=[]
for k,v in receipt['runs'].items():
 if k.startswith('operator-2048-inverse'):
  (base if 'baseline' in k else new).extend(v['samples_HIP_ms'])
receipt['primary_ABBA']={'order':['candidate','baseline','baseline','candidate'],'old_separate_ms':statistics.median(base),'fused_epilogue_ms':statistics.median(new),'speedup':statistics.median(base)/statistics.median(new)}
receipt['resources']={'VGPR':189,'SGPR':30,'LDS':57632,'private':0,'spills':0,'scratch_instructions':0,'native_F16_WMMA':16}
receipt['sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [root/'gfx1151.hsaco',root/'kernel.s',root/'candidate/lib/ggml-hip/libggml-hip.so.0.9.11',root/'baseline/lib/ggml-hip/libggml-hip.so.0.9.11']}
shutil.copyfile(root/'build.json',out/'build.json');shutil.copyfile(root/'kernel.s',out/'kernel.s')
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt['primary_ABBA'])
