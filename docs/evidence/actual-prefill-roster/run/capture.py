import sys,os,json,time,subprocess,signal,shutil,hashlib,urllib.request
from pathlib import Path
root=Path('/home/llm-server/ds41-adaptive-runtime')
sys.path.insert(0,str(root/'tools'))
from server import ServerConfig
from gpu_lock import exclusive_gpu
out=Path(__file__).resolve().parent
runtime=out/'runtime';runtime.mkdir(exist_ok=True)
paths=[root/'build/server/ds41-server']
lib=root/'build/server/runtime/deps/llama.cpp/ggml/src'
paths += [lib/'libggml.so.0',lib/'libggml-base.so.0',lib/'libggml-cpu.so.0',lib/'ggml-hip/libggml-hip.so.0']
for path in paths:shutil.copy2(path.resolve(),runtime/path.name)
config=ServerConfig.read(out/'server.toml');config.check_inputs(runtime/'ds41-server')
env=config.environment(dict(os.environ),profile=False)
env.update(LD_LIBRARY_PATH=str(runtime)+':/opt/rocm/lib',LUCE_DS41_PREFILL_ROSTER_DUMP_DIR=str(out/'snapshot'))
command=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','handle SIGPIPE nostop noprint pass','-ex','handle SIGTERM nostop noprint pass','-ex','run','-ex','thread apply all bt 12','--args']+config.command(runtime/'ds41-server')
receipt={'source':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'dirty':subprocess.check_output(['git','diff'],cwd=root,text=True),'command':command,'environment':{k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_','DS41_')) or k=='LD_LIBRARY_PATH'},'files':{p.name:hashlib.sha256((runtime/p.name).read_bytes()).hexdigest() for p in paths},'scope':'diagnostic actual four8192 fresh prompts; roster capture, NOT throughput qualification'}
(out/'receipt.json').write_text(json.dumps(receipt,indent=2))
(out/'vmstat-before.txt').write_text(Path('/proc/vmstat').read_text())
with exclusive_gpu(inherit=True) as lock, (out/'server.log').open('w') as log:
 process=subprocess.Popen(command,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
 result={'server_pid':process.pid}
 try:
  deadline=time.monotonic()+360
  while True:
   if process.poll() is not None:raise RuntimeError('server exited before ready')
   try:
    with urllib.request.urlopen('http://127.0.0.1:8144/health',timeout=1) as response:
     if response.status==200:break
   except OSError:pass
   if time.monotonic()>deadline:raise TimeoutError('server startup timeout')
   time.sleep(1)
  benchmark=[sys.executable,str(root/'tools/benchmark_concurrent.py'),'--url','http://127.0.0.1:8144','--streams','4','--context-tokens','8192','--output-tokens','1','--prefill-only','--workload','diverse','--deadline','300','--output',str(out/'requests')]
  (out/'benchmark-command.json').write_text(json.dumps(benchmark))
  with (out/'client.log').open('w') as client:
   measured=subprocess.run(benchmark,cwd=root,stdout=client,stderr=subprocess.STDOUT,timeout=330)
  result['benchmark_returncode']=measured.returncode
  result['manifests']=[str(p) for p in (out/'snapshot').glob('*/manifest.json')]
 except Exception as error:
  result['error']=repr(error)
 finally:
  if process.poll() is None:
   os.killpg(process.pid,signal.SIGTERM)
   try:process.wait(timeout=30)
   except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
  result['launcher_returncode']=process.returncode
  (out/'vmstat-after.txt').write_text(Path('/proc/vmstat').read_text())
  (out/'result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
if result.get('error') or result.get('benchmark_returncode') or not result.get('manifests'):raise SystemExit(1)
