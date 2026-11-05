#!/usr/bin/env python3
"""Run only explicitly coordinated existing-QB combined-profiler pilot.
Caller holds DS41 GPU flock. No build, model load, server launch or kernel edit.
"""
import pathlib,subprocess,json,os,hashlib,csv,time
p=pathlib.Path.home()/'.cache/ds41-runs/combined-cpu-hip-qb-pilot';p.mkdir(exist_ok=False)
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';binary=pathlib.Path.home()/'.cache/ds41-runs/ggml-qb2048/check-ggml-qb2048';frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/runtime')
collector=['/usr/bin/gprofng','collect','app','-a','off','-F','off','-p','10','-y','USR2,r','-o',str(p/'cpu.er'),'--',str(binary),'--run']
trace=['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--hip-trace','--marker-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(p/'sdk'),'--output-file','pilot','--']+collector
cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','handle SIGPROF nostop noprint pass','-ex','handle SIGUSR2 nostop noprint pass','-ex','run','--args']+trace
env=dict(os.environ,LD_LIBRARY_PATH=str(frozen)+':'+str(sdk/'lib')+':/opt/rocm/lib');receipt={'command':cmd,'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH'],'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'mode':'initiallyresumedUSR2,r; samecollector/signal/wrappercompositionasplannedserver','start_monotonic_ns':time.monotonic_ns()};(p/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n')
with(p/'driver.log').open('w')as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
receipt['returncode']=r.returncode;receipt['end_monotonic_ns']=time.monotonic_ns();(p/'completion.json').write_text(json.dumps(receipt,indent=2)+'\n');assert r.returncode==0
log=(p/'driver.log').read_text();assert 'unequal=0'in log and 'FP64_BF16_sample_maxabs=0'in log and 'PASS actual GGML Q_B control'in log
for kind in ['kernel_trace','hip_api_trace']:
 file=next((p/'sdk').glob('*'+kind+'.csv'));rows=list(csv.DictReader(file.open()));assert rows
with(p/'cpu-functions.txt').open('w')as f:subprocess.run(['gprofng','display','text','-functions',str(p/'cpu.er')],stdout=f,stderr=subprocess.STDOUT,check=True)
print('PILOT_NORMAL0_ORACLES_SDK_KERNEL_HIP_CPU_OUTPUT_READY',p)
