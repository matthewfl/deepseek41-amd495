import sys,os,subprocess,json,hashlib
from pathlib import Path
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from gpu_lock import exclusive_gpu
out=Path(__file__).resolve().parent
frozen=Path('/home/llm-server/ds41-benchmarks/prefill1600/single-context-baseline-v1/runtime')
compile_line=(out/'run.sh').read_text().splitlines()[2]
assert compile_line.startswith('/usr/bin/c++ ')
with exclusive_gpu(inherit=True):
 with (out/'compile.log').open('w') as log:
  subprocess.run(compile_line,shell=True,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90)
 env=dict(os.environ,DS41_BULK_PLACEMENT='1',LD_LIBRARY_PATH=str(frozen)+':/opt/rocm/lib')
 command=['timeout','--kill-after=5','150','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args','/home/llm-server/ds41-bulk-placement/placement-probe','5120','2304','8192','384','5']
 (out/'execution.json').write_text(json.dumps({'command':command,'frozen_libraries':str(frozen),'scope':'allcompact synthetic fulloperator; scratchaddressplacement only; no serving TPS claim'},indent=2)+'\n')
 with (out/'gdb.log').open('w') as log:
  result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
 (out/'exit.json').write_text(json.dumps({'returncode':result.returncode})+'\n')
 text=(out/'gdb.log').read_text()
 print(text[-5000:],flush=True)
 assert result.returncode==0 and 'exited normally' in text
 rows=[line for line in text.splitlines() if line.startswith('placement=')]
 assert len(rows)==8 and all('bitexact=1' in row for row in rows)
 (out/'results.json').write_text(json.dumps({'rows':rows,'normal_exit':True,'bitexact_all_outputs':True},indent=2)+'\n')
