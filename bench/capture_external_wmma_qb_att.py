#!/usr/bin/env python3
"""One numerical-only ATT capture of the unchanged fixed external Q_B kernel."""
import argparse,fcntl,hashlib,json,os,pathlib,re,signal,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--artifact',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();old=a.artifact.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();r=pathlib.Path(__file__).resolve().parents[1];build=json.loads((old/'plan.json').read_text());gate=json.loads((old.parent/'external-wmma-qb-source-v1/resource-gate.json').read_text());assert gate['PASS'];assert json.loads((old/'execution.json').read_text())['status']=='terminal0'
s=(old/'host.cu').read_text();s='#include <unistd.h>\n'+s;anchor=' auto external_gemm=[&]{';assert s.count(anchor)==1
s=s.replace(anchor,''' bool mapping_gate_done=false;
 auto external_gemm=[&]{if(!mapping_gate_done){const char*ack=std::getenv("DS41_CAPTURE_MAPS_ACK");if(!ack)throw std::runtime_error("missing mapping ack path");printf("MAPPING_READY pid%d\\n",int(getpid()));fflush(stdout);auto start=std::chrono::steady_clock::now();while(access(ack,F_OK)){if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>10)throw std::runtime_error("mapping ack deadline");usleep(10000);}mapping_gate_done=true;}''')
start=s.index(' std::puts("WARMUP_BEGIN');tail=s.index(' std::vector<uint16_t> after_w(',start);end=s.index(' auto med=',tail);cleanup=s.index(' BLAS(hipblasLtMatmulPreferenceDestroy(pref));',end)
s=s[:start]+s[tail:end]+' std::puts("PASS numerical_only_external_QB allOriginalOraclesAndImmutable1 noTiming1");fflush(stdout);\n'+s[cleanup:];(p/'host.cu').write_text(s)
compile=build['commands']['host'].copy();compile=[v.replace(str(old/'host.cu'),str(p/'host.cu')).replace(str(old/'host.o'),str(p/'host.o'))for v in compile]
link=build['commands']['link'].copy();link=[v.replace(str(old/'host.o'),str(p/'host.o')).replace(str(old/'external-output-b'),str(p/'probe'))for v in link]
for role,cmd in [('host',compile),('link',link)]:
 with(p/(role+'-build.log')).open('w')as f:subprocess.run(cmd,cwd=p,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
# Extract the actual already-compiled kernel image; do not rebuild device code.
subprocess.run(['objcopy','--dump-section','.hip_fatbin='+str(p/'kernel.fatbin'),str(old/'kernel.o')],check=True)
compiler=pathlib.Path(build['commands']['kernel'][3]);bundler=compiler.parent/'clang-offload-bundler';subprocess.run([str(bundler),'-unbundle','-type=o','-targets=hipv4-amdgcn-amd-amdhsa--gfx1151','-input='+str(p/'kernel.fatbin'),'-output='+str(p/'kernel.hsaco')],check=True)
base=json.loads((old.parent/'rocm714-vendor-plan-v2/PLAN.json').read_text())['arms']['wheel714'];env={k:v for k,v in os.environ.items()if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_','KOKKOS_TOOLS'))and k not in ['LD_PRELOAD','LD_AUDIT']}
for k in base['unset_environment']:env.pop(k,None)
env.update(base['set_environment']);sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';provider=old.parent/'iq2-gu-att/provider';aql=old.parent/'prefill-gu-counters/provider';env['LD_LIBRARY_PATH']+=':'+':'.join(map(str,[provider,aql,sdk/'lib']));env.update(DS41_LT_ONLY_ALGO_ID='1078',DS41_CAPTURE_MAPS_ACK=str(p/'maps-ack'),OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16')
expected={}
prior=(old/'q_b-2048.maps').read_text()
for stem in ['libhipblas.so','libhipblaslt.so','librocblas.so','libamdhip64.so','libhsa-runtime64.so']:
 paths={pathlib.Path(l.split()[-1]).resolve()for l in prior.splitlines()if stem in l};path,=paths;expected[str(path)]=sha(path)
files=[p/'host.cu',p/'host.o',p/'probe',p/'kernel.hsaco',old/'kernel.o',pathlib.Path(__file__),sdk/'bin/rocprofv3',provider/'librocprof-trace-decoder.so',aql/'libhsa-amd-aqlprofile64.so'];pins={str(f):sha(f)for f in files};pins.update(expected)
cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args','/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-include-regex','rocm_wmma_gemm::kernel_gemm_impl','--kernel-iteration-range','1','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(p/'capture'),'--output-file','external-qb','--',str(p/'probe'),'q_b','2048']
(p/'plan.json').write_text(json.dumps({'pins':pins,'expected_maps':expected,'compile':compile,'link':link,'argv':cmd,'env':{k:env[k]for k in ['LD_LIBRARY_PATH','DS41_LT_ONLY_ALGO_ID','DS41_CAPTURE_MAPS_ACK']},'scope':'unchanged selected kernel.o; numerical-only host preserves full finite/FP64/guard/immutable gates; one firstmatching cold ATT, not performance','gate':'no new variant authorized; analyze actual wait/operand schedule before considering a different algorithm','GPU_execution':'pending'},indent=2)+'\n')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert subprocess.run(['systemctl','--user','is-active','--quiet','ds41-server']).returncode!=0
 for f,h in pins.items():assert sha(pathlib.Path(f))==h
 t=time.monotonic();mapped=False;native=None
 with(p/'gdb.log').open('w')as log:
  child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print('START',child.pid,p,flush=True)
  try:
   while child.poll()is None:
    text=(p/'gdb.log').read_text(errors='replace');m=re.search('MAPPING_READY pid(\\d+)',text)
    if m and not mapped:
     native=int(m[1]);maps=(pathlib.Path('/proc')/str(native)/'maps').read_text();(p/'actual-loaded-maps.txt').write_text(maps)
     for f,h in expected.items():assert f in maps and sha(pathlib.Path(f))==h,f
     (p/'maps-ack').write_text('verified\n');mapped=True
    if time.monotonic()-t>120:raise TimeoutError('capture deadline')
    time.sleep(.05)
   rc=child.wait()
  except BaseException:
   os.killpg(child.pid,signal.SIGTERM)
   if native:
    try:os.kill(native,signal.SIGTERM)
    except ProcessLookupError:pass
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   raise
 for f,h in pins.items():assert sha(pathlib.Path(f))==h
 text=(p/'gdb.log').read_text();out={'returncode':rc,'seconds':time.monotonic()-t,'mapped_runtime_identity_PASS':mapped,'numerical_oracles_PASS':'PASS numerical_only_external_QB'in text and text.count('FULL_CHECK')==2,'pins_before_after_PASS':True,'scope':'cold ATT only, no performance comparison'};(p/'execution.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True);assert rc==0 and mapped and out['numerical_oracles_PASS']and'exited normally'in text
