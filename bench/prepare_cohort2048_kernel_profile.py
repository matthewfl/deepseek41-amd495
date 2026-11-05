from pathlib import Path
import json,shutil
src=Path('/home/llm-server/ds41-benchmarks/prefill1600/cohort2048-two-pass-four128k-v1')
out=src.parent/'cohort2048-two-pass-kernel-profile-v1';out.mkdir(exist_ok=True)
for name in ['server.toml','diagnostic_driver.py','snapshot-receipt.json']:
 shutil.copyfile(src/name,out/name)
if not (out/'runtime').exists():(out/'runtime').symlink_to((src/'runtime').resolve(),target_is_directory=True)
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
(out/'launch.py').write_text(s)
s=(src/'control.py').read_text().replace("'131072'","'16384'").replace("'3600'","'900'").replace('control128k','control16k')
s=s.replace("if 'fallback=preflight_ordinary512' in text or '[ds41-prefill-cohort] formed=0' in text:","if 'fallback=preflight_ordinary512' in text or 'fallback=ordinary512' in text or '[ds41-prefill-cohort] formed=0' in text or any('selected_rows=' in line and 'selected_rows=2048 ' not in line for line in text.splitlines() if '[ds41-prefill-preflight]' in line):")
s=s.replace('result=process\ntry:',"""result=process
text=(out/'server.log').read_text(errors='replace')
if 'selected_rows=2048 ' not in text or '[ds41-prefill-cohort] formed=1 members=4' not in text:
 os.kill(native,signal.SIGTERM)
 raise SystemExit('missing actual2048 four-member formation proof')
try:""")
(out/'control.py').write_text(s)
srcanalysis=Path('/home/llm-server/ds41-benchmarks/prefill1600/cohort1024-metadata-profile-v1/analyze.py')
s=srcanalysis.read_text().replace('synchronized1024','synchronized2048').replace("(r'flash_attn|indexed_attn','attention')","(r'ds4_prefill_two_pass::.*qk','attention_QK'),(r'ds4_prefill_two_pass::.*softmax','attention_softmax'),(r'ds4_prefill_two_pass::.*pv','attention_PV'),(r'ds4_prefill_two_pass::.*pack','attention_Qpack'),(r'flash_attn|indexed_attn','attention')")
(out/'analyze.py').write_text(s)
print(out)
