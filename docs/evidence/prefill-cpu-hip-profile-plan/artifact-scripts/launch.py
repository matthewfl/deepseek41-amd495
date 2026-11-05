import sys,os,json,subprocess,resource
from profile_clock import calibrate
from pathlib import Path
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from server import ServerConfig
from gpu_lock import exclusive_gpu
out=Path(__file__).resolve().parent
calibrate(out/'launch-clock.json')
nofile_before=resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE,(nofile_before[1],nofile_before[1]))
(out/'process-limits.json').write_text(json.dumps({'nofile_before':nofile_before,'nofile_effective':resource.getrlimit(resource.RLIMIT_NOFILE),'memlock':resource.getrlimit(resource.RLIMIT_MEMLOCK)},indent=2)+'\n')
config=ServerConfig.read(out/'server.toml')
binary=out/'runtime/ds41-server'
config.check_inputs(binary)
env=config.environment(dict(os.environ),profile=False)
env.update(LD_LIBRARY_PATH=str(out/'runtime')+':/opt/rocm/lib',LUCE_DS4_ROCTX='1',LUCE_DS41_PROFILE_DECODE_ONLY='0')
env.pop('LUCE_DS41_PREFILL_ROSTER_DUMP_DIR',None)  # keep diagnostic readback OFF
command=config.command(binary)
# Refuse to attach accidentally to an already-live process using this snapshot.
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit():continue
 try:
  if (entry/'exe').resolve()==binary.resolve():raise SystemExit('snapshot already live; wait for terminal')
 except OSError:pass
sdk=Path('/home/llm-server/.cache/ds41-sdk-attach-7.14')
command=['/usr/bin/gprofng','collect','app','-a','off','-F','off','-p','10','-y','USR2','-o',str(out/'cpu.er'),'--']+command
command=['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--hip-trace','--marker-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'sdk'),'--output-file','cohort16k-cpu-hip','--']+command
command=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','handle SIGPIPE nostop noprint pass','-ex','handle SIGTERM nostop noprint pass','-ex','handle SIGPROF nostop noprint pass','-ex','handle SIGUSR2 nostop noprint pass','-ex','run','-ex','sharedlibrary','-ex','thread apply all bt','--args']+command
(out/'launch-receipt.json').write_text(json.dumps({'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/llm-server/ds41-adaptive-runtime',text=True).strip(),'command':command,'environment':{k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_','DS41_')) or k=='LD_LIBRARY_PATH'},'scope':'fresh4x16K actual2048 CPU+HIPAPI+kernel+marker attribution, not128Kqualification; unchanged policy; instrumented result not an unprofiled speedup claim'},indent=2)+'\n')
with exclusive_gpu(inherit=True):
 with (out/'server.log').open('w') as log:
  result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
  (out/'launcher-result.json').write_text(json.dumps({'returncode':result.returncode})+'\n')
  raise SystemExit(result.returncode)
