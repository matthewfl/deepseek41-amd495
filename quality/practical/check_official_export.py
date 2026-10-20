#!/usr/bin/env python3
"""CPU-only mock-runtime and deadline tests; no transformer import/GPU/server."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import export_official as ex
import screen
assert 'ds41_model' not in sys.modules and 'torch' not in sys.modules

dataset={'system':'system','max_output_tokens':96,'cases':[{'id':'x','prompt':'question','expected':{}}]}
class Tokenizer:
    eos_token_id=0
    def encode(self,text,add_special_tokens):
        assert not add_special_tokens
        return [10,11]
native={'arch':'deepseek41','renderer':'native-built-in','thinking':False,'tools':False,
        'custom_template':False,'eos_id':0,'eos_chat_id':-1,
        'cases':[{'id':'x','rendered_prompt':'exact','prompt_token_ids':[10,11]}]}
rows,stops=ex.audit_prompts(dataset,native,Tokenizer(),lambda messages,**kwargs:'exact')
assert rows[0]['prompt_token_ids']==[10,11] and stops==[0]
for changed in ('text','tokens'):
    bad=json.loads(json.dumps(native))
    if changed=='text':bad['cases'][0]['rendered_prompt']='other'
    else:bad['cases'][0]['prompt_token_ids']=[12]
    try:ex.audit_prompts(dataset,bad,Tokenizer(),lambda messages,**kwargs:'exact');raise AssertionError('mismatch accepted')
    except ValueError:pass
seen=[];events=[];answers=iter([21,22,0])
def step(ids,position):seen.append((ids,position));return next(answers)
out=ex.generate([10,11],step,lambda ids:json.dumps(ids),[0],96,events.append)
assert seen==[([10,11],0),([21],2),([22],3)] and out['generated_token_ids']==[21,22]
assert out['sampled_token_ids']==[21,22,0] and out['finish_reason']=='stop' and len(events)==3
assert ex.generate([10],lambda *_:21,str,[0],2,lambda _:None)['finish_reason']=='length'
clock=iter([0,601])
try:ex.generate([10],lambda *_:21,str,[0],96,lambda _:None,now=lambda:next(clock));raise AssertionError('deadline accepted')
except TimeoutError:pass
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'record.json';ex.atomic_json(path,{'a':1});assert json.loads(path.read_text())=={'a':1}
    before=time.monotonic()
    code,timeout=ex.supervise([sys.executable,'-c','import time;time.sleep(30)'],Path(tmp)/'child.log',.1)
    assert timeout and code!=0 and time.monotonic()-before<3
    ref=Path(tmp)/'ref.json';ref.write_text(json.dumps({'dataset_sha256':'hash','cases':[{'id':'x','answer':'{}','finish_reason':'length'}]}))
    assert screen.compare_reference(ref,'hash',dataset['cases'])['totals']['unscored']==1
assert 'ds41_model' not in sys.modules and 'torch' not in sys.modules
print('PASS CPU native/official text+token mismatch gates, mock-runtime continuation positions/EOS/96cap, cooperative+hard subprocess deadlines, atomic progress, truncated reference unscored; no GPU/model/server imports')
# Exercise the production GDB command, inherited lease and common process group,
# using a CPU-only child. A prior multiline Python/end command failed this gate.
with tempfile.TemporaryDirectory() as tmp:
    lock=Path(tmp)/'lock';lock.touch()
    with lock.open('a') as lease:
        command=ex.gdb_command([sys.executable,'-c',
            f'import os;os.setpgid(0,os.getppid());os.fstat({lease.fileno()});print("GDB_LEASE_PASS",flush=True)'])
        code,timed=ex.supervise(command,Path(tmp)/'gdb.log',5,(lease.fileno(),))
        assert code==0 and not timed and 'GDB_LEASE_PASS' in (Path(tmp)/'gdb.log').read_text()
print('PASS production lazy-GDB command/inherited file lease/common timeout process-group; CPU child only')
from types import SimpleNamespace
from unittest.mock import patch
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp);cases_path=tmp/'cases.json';cases_path.write_text(json.dumps({'schema':1,'system':'system','max_output_tokens':96,'cases':[{'id':'x','prompt':'x','expected':{}}]}))
    _,data_hash=screen.load_cases(cases_path)
    prepared=tmp/'prepared.json';ex.atomic_json(prepared,{'cases_file':str(cases_path),'dataset_sha256':data_hash,'exporter_sha256':ex.file_hash(ex.__file__),'source_identity':'source'})
    args=SimpleNamespace(prepared=prepared,output=tmp/'out',expert_gib=1,debugger='none',gpu_lock=tmp/'mock-lock',retry_unscored=False)
    runs=[]
    def mock_worker(command,log,timeout,pass_fds):
        runs.append(command);assert timeout==600 and pass_fds
        ex.atomic_json(args.output/'x.json',{'id':'x','dataset_sha256':data_hash,'answer':'{}','finish_reason':'stop','evaluation':screen.score('{}',{})})
        return 0,False
    with patch.object(ex,'supervise',mock_worker):ex.export(args);ex.export(args)
    assert len(runs)==1 and json.loads((args.output/'answers.json').read_text())['complete']
    args.expert_gib=2
    try:ex.export(args);raise AssertionError('changed resume config accepted')
    except ValueError:pass
print('PASS actual export coordinator mocked-runtime resume/skips-complete/600s budget/inherited lease/identity mismatch; temporary mock lock only')
