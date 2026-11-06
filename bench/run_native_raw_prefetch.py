#!/usr/bin/env python3
"""Qualified native raw-prefetch isolated relink and full pipeline ABBA."""
import hashlib,json,os,pathlib,re,shlex,shutil,subprocess,time,signal,sys
p=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch-big-only';build=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server');frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime');candidate=p/'lib';candidate.mkdir(exist_ok=True)
for f in frozen.glob('*.so*'):
 if f.is_file():shutil.copy2(f,candidate/f.name)
link=shlex.split((p/'ninja-commands.txt').read_text().splitlines()[-2])[2:-2];link[link.index('-o')+1]=str(candidate/'libggml-hip.so.0');idx=next(i for i,x in enumerate(link)if x.endswith('/mmb.cu.o'));link[idx]=str(p/'mmb-native-raw-prefetch.o')
signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
records=[]
def run(name,cmd,env=None,cwd=None,limit=90):
 t=time.time()
 if (p/'STOP').exists():raise RuntimeError('Stop requested between children')
 with (p/(name+'.log')).open('w')as f:
  process=subprocess.Popen(cmd,env=env,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  tracked={process.pid};groups={process.pid}
  def descendants():
   parents={}
   for proc in pathlib.Path('/proc').glob('[0-9]*'):
    try:parents[int(proc.name)]=int((proc/'stat').read_text().rsplit(') ',1)[1].split()[1])
    except (OSError,ValueError,IndexError):pass
   changed=True
   while changed:
    before=len(tracked);tracked.update(pid for pid,parent in parents.items()if parent in tracked);changed=len(tracked)!=before
   for pid in tracked:
    try:groups.add(os.getpgid(pid))
    except ProcessLookupError:pass
  try:
   deadline=time.monotonic()+limit
   while process.poll() is None:
    descendants()
    if time.monotonic()>deadline:raise subprocess.TimeoutExpired(cmd,limit)
    time.sleep(.02)
   rc=process.returncode
  finally:
   # GDB inferiors may use a different PGID. Track descendants throughout,
   # then kill/reap all known groups/PIDs before releasing the outer flock.
   descendants()
   for pgid in groups:
    if pgid==os.getpgrp():continue
    try:os.killpg(pgid,signal.SIGKILL)
    except ProcessLookupError:pass
   for pid in tracked:
    try:os.kill(pid,signal.SIGKILL)
    except ProcessLookupError:pass
   process.wait()
   for _ in range(100):
    live=[]
    for pid in tracked:
     try:
      if pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()[0]!='Z':live.append(pid)
     except OSError:pass
    if not live:break
    time.sleep(.01)
   assert not live,('surviving child processes',live)
 records.append({'name':name,'returncode':rc,'seconds':time.time()-t});(p/'run-completion.json').write_text(json.dumps(records,indent=2));assert rc==0,name
run('link',link,cwd=build)
# Add only host-side full BF16 hidden dumps to the already-qualified fixture.
plan=json.loads((pathlib.Path.home()/'.cache/ds41-runs/native-packet-current1024-att/plan.json').read_text());cmd=[x.replace('-DDS41_PREFILL_NATIVE_EXPERTS=1','-DDS41_PREFILL_NATIVE_EXPERTS=48') if '--native48' in sys.argv else x for x in plan['compile']];src=pathlib.Path(cmd[cmd.index('-o')-7]) if False else pathlib.Path('/home/llm-server/ds41-raw-ring-tail/bench/prefill_ffn_four_chunks.cpp');text=src.read_text();anchor='        if(dump_path)dump_values.insert(dump_values.end(),actual.begin(),actual.end());';assert anchor in text
text=text.replace(anchor,anchor+'''
        if(const char *path=std::getenv("DS41_NATIVE_HIDDEN_DUMP")) {
            auto layout=ggml_ds41_bulk_layout(D,H,R,N,E);
            std::vector<uint16_t> h(size_t(N)*R*H);
            ggml_backend_tensor_get(combined->src[5],h.data(),layout.hidden,h.size()*2);
            FILE *f=fopen(path,scenario?"ab":"wb");assert(f);assert(fwrite(h.data(),2,h.size(),f)==h.size());assert(!fclose(f));
        }
''');host=p/'host.cpp';host.write_text(text);cmd=[str(host) if x==str(src) else x for x in cmd];cmd[cmd.index('-o')+1]=str(p/'pipeline');run('hostcompile',cmd)
exe=str(p/'pipeline');gdb=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','--args',exe,'--run'];results=[];hashes={}
for knob in ([0] if '--native48' in sys.argv else [0,1]):
 for turn,arm in enumerate(['baseline','candidate','candidate','baseline']):
  name=f'q{knob}-{turn}-{arm}';env=os.environ.copy();env.update({'LD_LIBRARY_PATH':str(frozen if arm=='baseline' else candidate)+':/opt/rocm/lib','DS41_FFN_NATIVE_DIR':str(pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads'),'DS41_FFN_EVENT_REPEATS':'7','DS41_FFN_NATIVE_ATT_Q1024':str(knob),'DS41_FFN_OUTPUT_DUMP':str(p/'final.bin'),'DS41_NATIVE_HIDDEN_DUMP':str(p/'hidden.bin')});run(name,gdb,env=env)
  log=(p/(name+'.log')).read_text();assert 'exited normally' in log
  rows=[dict(re.findall(r'(\w+)=([^ ]+)',x)) for x in log.splitlines()if x.startswith('RESULT ')];assert len(rows)==3 and all(x['bitexact']=='1' and float(x['replay_NMSE'])==0 for x in rows)
  h={}
  for kind in ['hidden','final']:
   z=hashlib.sha256()
   with(p/(kind+'.bin')).open('rb')as f:
    for part in iter(lambda:f.read(8<<20),b''):z.update(part)
   h[kind]=z.hexdigest()
  if knob not in hashes:hashes[knob]=h
  assert hashes[knob]==h,'cross-library full hidden/final mismatch'
  results.append({'name':name,'rows':rows,'full_output_hashes':h});(p/'results.json').write_text(json.dumps(results,indent=2))
print('PASS fullhidden/final cross-library exact; process count',len(results))
