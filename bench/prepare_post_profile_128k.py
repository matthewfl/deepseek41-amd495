#!/usr/bin/env python3
"""Prepare only: reuse the original full128K kernel+marker protocol, never launch."""
import argparse, hashlib, json, pathlib, shutil

p = argparse.ArgumentParser()
p.add_argument('--output', type=pathlib.Path, required=True)
a = p.parse_args()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=False)
original = pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1')
for name in ['server.toml', 'profile_clock.py', 'diagnostic_driver.py', 'analyze.py', 'analyze_bands.py']:
    shutil.copy2(original/name, out/name)
s = (original/'launch.py').read_text()
s = s.replace('import sys,os,json,subprocess', 'import sys,os,json,subprocess,resource')
s = s.replace("calibrate(out/'launch-clock.json')", """# Set limits before SDK/GDB/native inheritance; no power or memory-policy change.
soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
assert hard>=524288, (soft,hard)
resource.setrlimit(resource.RLIMIT_NOFILE,(524288,hard))
assert resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]==resource.RLIM_INFINITY, 'unlimited memlock required'
(out/'launcher-limits.json').write_text(json.dumps({'nofile':resource.getrlimit(resource.RLIMIT_NOFILE),'memlock':resource.getrlimit(resource.RLIMIT_MEMLOCK)})+'\\n')
assert (out/'snapshot-receipt.json').exists(), 'snapshot only after paired build91723 normal0'
calibrate(out/'launch-clock.json')""")
s = s.replace('fresh4x128K actual2048 full kernel+marker profile; unchanged policy; instrumented result not an unprofiled speedup claim', 'fresh4x128K actual2048 post-profile optimizations; original kernel+marker protocol; instrumented comparison not unprofiled speedup')
assert '--hip-trace' not in s and 'gprofng' not in s
(out/'launch.py').write_text(s)
s = (original/'control.py').read_text()
needle="calibrate(out/'query-clock-after.json')"
s = s.replace(needle, """summary=json.loads((out/'control128k/summary.json').read_text())
rows=summary.get('results',[])
fresh_ok=(summary.get('accepted') is True and len(rows)==4 and
 sum(r.get('prefilled_tokens',0) for r in rows)==524288 and
 all(r.get('actual_prompt_tokens')==131072 and r.get('prefilled_tokens')==131072 and
     r.get('cached_prefix_tokens')==0 and r.get('uncached_prompt') is True for r in rows))
if result.returncode!=0 or not fresh_ok:
 (out/'control-result.json').write_text(json.dumps({'returncode':1,'native_pid':native,'reason':'driver failure or fresh524288 guard'})+'\\n')
 os.kill(native,signal.SIGTERM)
 raise SystemExit('fresh524288 qualification failed')
"""+needle)
assert "'--deadline','3600'" in s and 'range(900)' in s
(out/'control.py').write_text(s)
s = (original/'snapshot.py').read_text().replace('d39802f','16dace9e').replace('18685','91723')
s = s.replace("'16dace9e..HEAD'", "'16dace9e'")
s = s.replace('runtime changed since Q2 production build: verify/rebuild paired artifacts before snapshot', 'runtime changed since paired16dace9e build91723: verify/rebuild before snapshot')
(out/'snapshot.py').write_text(s)
plan={'scope':'prepared only; snapshot and launch NOT executed','reference_artifact':str(original),'runtime_production_commit':'16dace9e','required_paired_build_normal0':91723,'context_capacity':401408,'slots':4,'member_rows':2048,'fresh_tokens':524288,'streams':4,'tokens_per_stream':131072,'ready_deadline_seconds':900,'workload_deadline_seconds':3600,'profile':['--kernel-trace','--marker-trace'],'excluded':['gprofng','HIP API trace'],'nofile_soft':524288,'memlock':'unlimited, unchanged','config_sha256':hashlib.sha256((out/'server.toml').read_bytes()).hexdigest(),'reference_config_sha256':hashlib.sha256((original/'server.toml').read_bytes()).hexdigest(),'commands_after_parent_release':[['python3',str(out/'snapshot.py')],['python3',str(out/'launch.py')],['python3',str(out/'control.py')],['python3',str(out/'analyze.py')],['python3',str(out/'analyze_bands.py'),str(out),'--output',str(out/'band-analysis.json')]],'note':'Launcher holds shared GPU flock; controller separate. Original workload/precision/power/guard unchanged. No microbenchmarks during run.'}
assert plan['config_sha256']==plan['reference_config_sha256']
(out/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
for path in out.glob('*.py'):
    compile(path.read_text(),str(path),'exec')
print(out/'PLAN.json')
