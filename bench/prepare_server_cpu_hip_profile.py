#!/usr/bin/env python3
"""Prepare attribution artifact scripts only; does not snapshot/load/run server."""
import argparse,pathlib,json,subprocess,hashlib
p=argparse.ArgumentParser();p.add_argument('--base',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--build-commit',required=True);p.add_argument('--build-session',required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
for n in ['profile_clock.py','diagnostic_driver.py','server.toml']:
 (out/n).write_bytes((a.base/n).read_bytes())
s=(a.base/'snapshot.py').read_text().replace('d39802f',a.build_commit).replace('18685',str(a.build_session)).replace('Q2 production build','declared combined production build');(out/'snapshot.py').write_text(s)
s=(a.base/'launch.py').read_text()
s=s.replace('import sys,os,json,subprocess','import sys,os,json,subprocess,resource')
s=s.replace("calibrate(out/'launch-clock.json')","calibrate(out/'launch-clock.json')\nnofile_before=resource.getrlimit(resource.RLIMIT_NOFILE)\nresource.setrlimit(resource.RLIMIT_NOFILE,(nofile_before[1],nofile_before[1]))\n(out/'process-limits.json').write_text(json.dumps({'nofile_before':nofile_before,'nofile_effective':resource.getrlimit(resource.RLIMIT_NOFILE),'memlock':resource.getrlimit(resource.RLIMIT_MEMLOCK)},indent=2)+'\\n')")
s=s.replace("'--kernel-trace','--marker-trace'","'--kernel-trace','--hip-trace','--marker-trace'")
s=s.replace("command=['/usr/bin/python3',str(sdk/'bin/rocprofv3')", "command=['/usr/bin/gprofng','collect','app','-a','off','-F','off','-p','10','-y','USR2','-o',str(out/'cpu.er'),'--']+command\ncommand=['/usr/bin/python3',str(sdk/'bin/rocprofv3')")
s=s.replace("'-ex','handle SIGTERM nostop noprint pass',", "'-ex','handle SIGTERM nostop noprint pass','-ex','handle SIGPROF nostop noprint pass','-ex','handle SIGUSR2 nostop noprint pass',")
s=s.replace('cohort-prefill128k4','cohort16k-cpu-hip').replace('fresh4x128K actual2048 full kernel+marker profile','fresh4x16K actual2048 CPU+HIPAPI+kernel+marker attribution, not128Kqualification');(out/'launch.py').write_text(s)
s=(a.base/'control.py').read_text().replace("'131072'","'16384'").replace("'3600'","'900'").replace('control128k','control16k').replace('four fresh128K profile complete','four fresh16K attribution profile complete')
marker="with (out/'control-driver.log').open('w') as log:"
assert s.count(marker)==1
s=s.replace(marker,"""cpu_gate_events=[]
def cpu_gate(action):
 # Reauthenticate every signal, not just once at readiness. The frozen native
 # has no application SIGUSR2 handler; gprofng owns the paused/resume gate.
 if (Path('/proc')/str(native)/'exe').resolve()!=(out/'runtime/ds41-server').resolve():
  raise RuntimeError('native identity changed before CPU sampling signal')
 if not (out/'cpu.er').exists():raise RuntimeError('gprofng experiment not initialized')
 before={'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns()}
 os.kill(native,signal.SIGUSR2)
 cpu_gate_events.append({'action':action,'pid':native,'signal':'SIGUSR2','before':before,
  'after':{'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns()}})
 (out/'cpu-gate-events.json').write_text(json.dumps(cpu_gate_events,indent=2)+'\\n')
cpu_gate('resume_after_ready')
"""+marker)
needle="calibrate(out/'query-clock-after.json')";assert s.count(needle)==1;s=s.replace(needle,"cpu_gate('pause_after_requests')\n"+needle)
(out/'control.py').write_text(s)
for n in ['launch.py','control.py','snapshot.py']:
 compile((out/n).read_text(),str(out/n),'exec')
(out/'PLAN.json').write_text(json.dumps({'status':'PREPARED_ONLY, noGPU/build/snapshot/run','base_protocol':str(a.base.resolve()),'declared_build_commit':a.build_commit,'declared_build_session':a.build_session,'commands':{'snapshot':['python3',str(out/'snapshot.py')],'launch':['python3',str(out/'launch.py')],'controller':['python3',str(out/'control.py')]},'script_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest()for q in out.glob('*.py')},'scope':'4fresh16K attribution,401408capacity4slots,T2048; initiallypausedgprofngCPU; SDKHIPAPI/kernel/markers; no128KTPSclaim'},indent=2)+'\n');print(out)
