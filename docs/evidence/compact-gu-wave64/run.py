import fcntl,json,os,signal,subprocess,pathlib,time
out=pathlib.Path(__file__).resolve().parent
results=[]
def descendants(root):
 pending=[root];seen=set()
 while pending:
  p=pending.pop()
  if p in seen:continue
  seen.add(p)
  try:pending.extend(int(x) for x in pathlib.Path(f'/proc/{p}/task/{p}/children').read_text().split())
  except FileNotFoundError:pass
 return seen
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for q in (128,341):
  command=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'fixture'),str(q)]
  with (out/f'gdb-q{q}.log').open('w') as log:
   process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
   known={process.pid};deadline=time.monotonic()+240
   while process.poll() is None and time.monotonic()<deadline:
    known|=descendants(process.pid);time.sleep(.1)
   if process.poll() is None:
    known|=descendants(process.pid)
    for pid in known:
     try:os.kill(pid,signal.SIGKILL)
     except ProcessLookupError:pass
    process.wait();raise RuntimeError('fixture timeout; killed recorded descendants')
   rc=process.returncode
   results.append({'queries':q,'returncode':rc,'gdb_log':str(out/f'gdb-q{q}.log')})
   (out/'run-result.json').write_text(json.dumps(results,indent=2))
   print('TERMINAL',q,rc,flush=True)
   if rc:raise SystemExit(rc)
