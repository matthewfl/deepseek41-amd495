import json,subprocess,time
from pathlib import Path
out=Path(__file__).resolve().parent
start=time.monotonic()
while not (out/'launcher-result.json').exists():
 if time.monotonic()-start>7200:raise SystemExit('observation deadline; inspect same native/session before any restart')
 time.sleep(5)
for name in ['launcher-result.json','control-result.json']:
 r=json.loads((out/name).read_text())
 if r['returncode']!=0:raise SystemExit('terminal failure: '+name+' '+str(r))
root=Path('/home/llm-server/ds41-adaptive-runtime')
commands=[['python3',str(out/'analyze.py')],['python3',str(out/'analyze_bands.py'),str(out),'--output',str(out/'band-analysis.json')],['python3',str(root/'bench/compare_full128k_profiles.py'),'--old',str(out.parent/'four128k-fused64-marker-profile-v1'),'--new',str(out),'--output',str(out/'comparison.json')]]
for i,command in enumerate(commands):
 with (out/('analysis-step-'+str(i)+'.log')).open('w') as log:
  r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
 if r.returncode:raise SystemExit('analysis command failed: '+str(command))
(out/'analysis-complete.json').write_text(json.dumps({'returncode':0,'commands':commands},indent=2)+'\n')
