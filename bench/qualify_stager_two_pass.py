import pathlib,json,shlex,subprocess,os
import argparse
a=argparse.ArgumentParser();a.add_argument('--main',type=pathlib.Path,required=True);a.add_argument('--output',type=pathlib.Path,required=True);a.add_argument('--rows',type=int,choices=[1024,2048],default=1024);a.add_argument('--backends',type=pathlib.Path,required=True);args=a.parse_args()
r=pathlib.Path(__file__).resolve().parents[1];main=args.main.resolve();b=main/'build/server';o=args.output.resolve();o.mkdir(parents=True,exist_ok=True)
c=next(x for x in json.loads((b/'compile_commands.json').read_text()) if x['file'].endswith('/prefill/check_stager_executor.cpp'));cmd=shlex.split(c['command']);oldobj=cmd[cmd.index('-o')+1];obj=o/'fixture.o';cmd[cmd.index('-o')+1]=str(obj);cmd=[x.replace(str(main),str(r)) for x in cmd]
if not os.environ.get('DS41_REUSE_FIXTURE'):
 with (o/'compile.log').open('w') as f:subprocess.run(cmd,cwd=c['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
line=subprocess.check_output(['ninja','-C',str(b),'-t','commands','ds41-gpu-stager_executor'],text=True).strip().splitlines()[-1];assert line.startswith(': && ') and line.endswith(' && :');link=shlex.split(line[5:-5]);link[link.index(oldobj)]=str(obj);link[link.index('-o')+1]=str(o/'fixture')
if not os.environ.get('DS41_REUSE_FIXTURE'):
 with (o/'link.log').open('w') as f:subprocess.run(link,cwd=b,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
(o/'commands.json').write_text(json.dumps({'compile':cmd,'link':link},indent=2)+'\n')
env=dict(os.environ);env.update(json.loads((main/'docs/evidence/four-stream-pad8-screen-16k/launch-receipt.json').read_text())['environment']);env.update({'DS41_COHORT_FIXTURE':'1','DS41_COHORT_ROWS':str(args.rows),'DS41_COHORT_MEMBERS':'2','DS41_METADATA_LONG':'1','DS41_COHORT_SHARED_MXFP8':'1','DS41_COHORT_OWNER_COMPARE':'1'})
for key in ['LUCE_DS41_CAUSAL_DECODER_TAIL','LUCE_DS41_KV_ONLY_SOURCE_PREFIX']: env.pop(key,None)
for label in ['baseline','candidate']:
 lib=args.backends/label/'lib';env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib';env['DS41_COHORT_STATE_DUMP']=str(o/f'{label}-states.bin');env['DS41_COHORT_ATTENTION_DUMP']=str(o/f'{label}-attention.bin');env.pop('DS41_REQUIRE_TWO_PASS',None)
 if label=='candidate':env['DS41_REQUIRE_TWO_PASS']='1'
 command=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(o/'fixture'),'2','0']
 with (o/f'{label}.log').open('w') as f:result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=90)
 text=(o/f'{label}.log').read_text();assert result.returncode==0 or ('FAIL cohortstatenumericbudget' in text and 'STAGER_AUTHORITY' in text),(label,result.returncode)
 print(label,'terminal',result.returncode,flush=True)
