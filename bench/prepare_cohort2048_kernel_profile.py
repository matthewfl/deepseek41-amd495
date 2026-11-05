from pathlib import Path
import json,shutil,argparse
parser=argparse.ArgumentParser()
parser.add_argument("--markers",action="store_true")
parser.add_argument("--runtime",type=Path)
parser.add_argument("--output",type=Path)
args=parser.parse_args()
if args.markers and args.runtime is None:parser.error("--markers requires an explicit rebuilt diagnostic --runtime")
src=Path('/home/llm-server/ds41-benchmarks/prefill1600/cohort2048-two-pass-four128k-v1')
out=args.output or src.parent/('cohort2048-two-pass-marker-profile-v1' if args.markers else 'cohort2048-two-pass-kernel-profile-v1');out.mkdir(exist_ok=True)
runtime=(args.runtime or src/'runtime').resolve()
if (out/'runtime').exists() and (out/'runtime').resolve()!=runtime:raise SystemExit('refusing to replace existing runtime')
for name in ['server.toml','diagnostic_driver.py']:
 shutil.copyfile(src/name,out/name)
snapshot=runtime.parent/'snapshot-receipt.json'
if not snapshot.is_file():raise SystemExit('explicit runtime needs its own snapshot-receipt.json in parent')
shutil.copyfile(snapshot,out/'snapshot-receipt.json')
(out/'prepared-mode.json').write_text(json.dumps({'marker_mode':args.markers,'runtime':str(runtime),'status':'prepared only; marker mode requires newly compiled diagnostic scopes'},indent=2)+'\n')
if not (out/'runtime').exists():(out/'runtime').symlink_to(runtime,target_is_directory=True)
s=(src/'launch.py').read_text()
s=s.replace("command=config.command(binary)","""command=config.command(binary)
# Refuse to attach accidentally to an already-live process using this snapshot.
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit():continue
 try:
  if (entry/'exe').resolve()==binary.resolve():raise SystemExit('snapshot already live; wait for terminal')
 except OSError:pass
sdk=Path('/home/llm-server/.cache/ds41-sdk-attach-7.14')
command=['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'sdk'),'--output-file','cohort-prefill16k4','--']+command""")
s=s.replace("'scope':'unprofiled fresh4x128K chunk2048 canonical-arena and two-pass attention; target qualification requires measured>=1600TPS'","'scope':'kernel-only fresh4x16K actual2048 profile; not128K goal qualification; runtime reused immutable source snapshot'")
if args.markers:
 s=s.replace("LUCE_DS4_ROCTX='0'","LUCE_DS4_ROCTX='1'").replace("'--kernel-trace',","'--kernel-trace','--marker-trace',")
s=s.replace('import sys,os,json,subprocess','import sys,os,json,subprocess\nfrom profile_clock import calibrate')
s=s.replace("config=ServerConfig.read","calibrate(out/'launch-clock.json')\nconfig=ServerConfig.read")
(out/'launch.py').write_text(s)
s=(src/'control.py').read_text().replace("'131072'","'16384'").replace("'3600'","'900'").replace('control128k','control16k')
s=s.replace("if 'fallback=preflight_ordinary512' in text or '[ds41-prefill-cohort] formed=0' in text:","if 'fallback=preflight_ordinary512' in text or 'fallback=ordinary512' in text or '[ds41-prefill-cohort] formed=0' in text or any('selected_rows=' in line and 'selected_rows=2048 ' not in line for line in text.splitlines() if '[ds41-prefill-preflight]' in line):")
s=s.replace('result=process\ntry:',"""result=process
text=(out/'server.log').read_text(errors='replace')
if 'selected_rows=2048 ' not in text or '[ds41-prefill-cohort] formed=1 members=4' not in text:
 os.kill(native,signal.SIGTERM)
 raise SystemExit('missing actual2048 four-member formation proof')
try:""")
s=s.replace('import json,time,urllib.request,subprocess,os,signal','import json,time,urllib.request,subprocess,os,signal\nfrom profile_clock import calibrate')
s=s.replace("for name in ['initial']:","calibrate(out/'query-clock-before.json')\nfor name in ['initial']:")
s=s.replace('result=process\ntext=',"result=process\ncalibrate(out/'query-clock-after.json')\ntext=")
(out/'control.py').write_text(s)
srcanalysis=Path('/home/llm-server/ds41-benchmarks/prefill1600/cohort1024-metadata-profile-v1/analyze.py')
s=srcanalysis.read_text().replace('synchronized1024','synchronized2048').replace("(r'flash_attn|indexed_attn','attention')","(r'ds4_prefill_two_pass::.*qk','attention_QK'),(r'ds4_prefill_two_pass::.*softmax','attention_softmax'),(r'ds4_prefill_two_pass::.*pv','attention_PV'),(r'ds4_prefill_two_pass::.*pack','attention_Qpack'),(r'flash_attn|indexed_attn','attention')")
s=s.replace('def family(n):', '''# SDK timestamp source was previously identified as CLOCK_BOOTTIME.
# Bracket fresh readings rather than assuming MONOTONIC equivalence.
cal=[json.loads((p/name).read_text()) for name in ['query-clock-before.json','query-clock-after.json']]
offset=sum(c['offset_ns'] for c in cal)//2
clock_error=max(c['error_ns'] for c in cal)+abs(cal[1]['offset_ns']-cal[0]['offset_ns'])//2
a+=offset;b+=offset
def family(n):''')
s=s.replace("'clock':'CLOCK_MONOTONIC assumed from SDK platform convention; not freshly calibrated in this run'","'clock':{'sdk_source':'CLOCK_BOOTTIME (prior SDK source calibration)','query_source':'CLOCK_MONOTONIC','translation_offset_ns':offset,'boundary_uncertainty_ns':clock_error,'fresh_brackets':cal}")
(out/'analyze.py').write_text(s)
(out/'profile_clock.py').write_text('''import time,json
from pathlib import Path
def calibrate(path):
 samples=[]
 for _ in range(9):
  before=time.monotonic_ns()
  boot=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  after=time.monotonic_ns()
  samples.append({'monotonic_before_ns':before,'boottime_ns':boot,'monotonic_after_ns':after,'offset_ns':boot-(before+after)//2,'error_ns':(after-before+1)//2})
 best=min(samples,key=lambda s:s['error_ns'])
 value=dict(best,samples=samples,source='CLOCK_BOOTTIME bracketed by CLOCK_MONOTONIC; midpoint estimate')
 Path(path).write_text(json.dumps(value,indent=2)+'\\n')
 return value
''')
print(out)
