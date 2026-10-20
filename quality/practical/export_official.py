#!/usr/bin/env python3
"""CPU prompt preparation by default; official GPU export requires --run-gpu.

Each case executes in a killable isolated process under one shared GPU flock.
Default preparation uses CPU tokenization only; ds41_model is imported only in GPU workers.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from urllib.parse import quote
import screen

RUNTIME_FILES = ('python/ds41_model.py','python/ds41_checkpoint.py','python/ds41_official_kernels.py')
SOURCE_PRECISION = 'Released FP4/FP8/BF16; TargetRuntime reference math; no additional expert quantization'


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending-' + str(os.getpid()))
    with tmp.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def metadata(catalog):
    uri = 'file:' + quote(str(Path(catalog).resolve()), safe='/') + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as db:
        return dict(db.execute('SELECT key,value FROM metadata'))


def audit_prompts(dataset, native, tokenizer, official_encoder):
    if (native.get('arch') != 'deepseek41' or native.get('renderer') != 'native-built-in'
            or native.get('thinking') is not False or native.get('tools') is not False
            or native.get('custom_template') is not False):
        raise ValueError('only audited native deepseek41 built-in thinking-off/no-tools supported')
    rows = native['cases']
    if [x['id'] for x in rows] != [x['id'] for x in dataset['cases']]:
        raise ValueError('native case order/identity mismatch')
    prepared = []
    for case, row in zip(dataset['cases'], rows):
        messages = [{'role':'system', 'content':dataset['system']}, {'role':'user', 'content':case['prompt']}]
        rendered = official_encoder(messages, thinking_mode='chat', add_default_bos_token=True)
        if rendered != row['rendered_prompt']:
            raise ValueError('official/native rendered prompt mismatch: ' + case['id'])
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if ids != row['prompt_token_ids']:
            raise ValueError('official/native tokenizer mismatch: ' + case['id'])
        if not ids or len(ids) + dataset['max_output_tokens'] > 512:
            raise ValueError('prompt+reply exceeds bounded512 reference context')
        prepared.append({'id':case['id'], 'rendered_prompt':rendered,
                         'rendered_prompt_sha256':screen.digest(rendered.encode()),
                         'prompt_token_ids':ids,
                         'prompt_token_ids_sha256':screen.digest(json.dumps(ids,separators=(',',':')).encode())})
    native_stops = sorted({x for x in (native['eos_id'], native['eos_chat_id']) if x >= 0})
    if tokenizer.eos_token_id not in native_stops:
        raise ValueError('reference/native EOS mismatch')
    return prepared, native_stops


def prepare(args):
    dataset, data_hash = screen.load_cases(args.cases)
    meta = metadata(args.catalog)
    source_root = Path(meta['source_root'])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source_root, local_files_only=True, trust_remote_code=False)
    encoder_path = source_root/'encoding/encoding.py'
    spec = importlib.util.spec_from_file_location('ds41_practical_official_encoding', encoder_path)
    encoder = importlib.util.module_from_spec(spec); spec.loader.exec_module(encoder)
    # Actual native CPU code, not a Python recreation of native rendering/tokenization.
    result = subprocess.run([str(args.native_helper.resolve()), str(args.native_gguf.resolve()), str(args.cases.resolve())],
                            check=True, capture_output=True, text=True, timeout=120)
    native = json.loads(result.stdout)
    rows, stop_ids = audit_prompts(dataset, native, tokenizer, encoder.encode_messages)
    native_sources = {p:file_hash(args.native_root/p) for p in (
        'server/src/server/chat_template.cpp', 'server/src/server/chat_template.h',
        'server/src/server/tokenizer.cpp', 'server/src/server/tokenizer.h')}
    record = {'schema':1, 'status':'PREPARED_CPU_ONLY', 'dataset_sha256':data_hash,
        'cases_file':str(args.cases.resolve()), 'catalog':str(args.catalog.resolve()),
        'catalog_sha256':file_hash(args.catalog), 'source_identity':meta['source_identity'],
        'source_root':str(source_root), 'source_precision':SOURCE_PRECISION,
        'official_assets':{p:file_hash(source_root/p) for p in ('encoding/encoding.py','tokenizer.json','tokenizer_config.json','inference/model.py','config.json')},
        'native_helper_sha256':file_hash(args.native_helper), 'native_audit_stdout_sha256':screen.digest(result.stdout.encode()), 'native_sources':native_sources,
        'native_gguf_descriptor':{'path':str(args.native_gguf.resolve()), 'bytes':args.native_gguf.stat().st_size,
                                 'scope':'pathname/size only; not a full checkpoint hash'},
        'prompt_audit_scope':'Exact actual built-in native renderer bytes and GGUF tokenizer IDs vs official encoder and HF tokenizer. Requires native HTTP to use same built-in deepseek41/thinking-off/no-tools; custom templates unsupported.',
        'max_output_tokens':dataset['max_output_tokens'], 'max_context':512,
        'stop_token_ids':stop_ids, 'cases':rows,
        'runtime_root':str(args.runtime_root.resolve()),
        'runtime_files':{str(p.relative_to(args.runtime_root)):file_hash(p)
                         for p in sorted((args.runtime_root/'python').glob('*.py'))},
        'runtime_native_library_sha256':file_hash(args.runtime_root/'build/libds41_native_ffi.so'),
        'exporter_sha256':file_hash(__file__)}
    if args.prepared.exists():
        raise ValueError('prepared artifact exists; do not overwrite prompt audit')
    atomic_json(args.prepared, record)
    print('CPU prompt audit prepared:', args.prepared)


def generate(prompt, step, decode, stop_ids, maximum, emit, now=time.monotonic, deadline=600):
    """Pure control loop; step(tokens,position)->int. CPU mockable."""
    started = now(); sampled = []; output = []; finish = 'length'; times = []
    for i in range(maximum):
        if now() - started >= deadline:
            raise TimeoutError('reference case deadline')
        before = now()
        token = int(step(prompt if i == 0 else [output[-1]], 0 if i == 0 else len(prompt)+i-1))
        times.append(now()-before); sampled.append(token)
        if token in stop_ids:
            finish = 'stop'
        else:
            output.append(token)
        emit({'sampled_token_ids':sampled.copy(), 'generated_token_ids':output.copy(),
              'answer':decode(output), 'finish_reason':finish if token in stop_ids else 'in_progress',
              'step_wall_seconds':times.copy(), 'generation_wall_seconds':now()-started})
        if token in stop_ids:
            break
    return {'sampled_token_ids':sampled, 'generated_token_ids':output, 'answer':decode(output),
            'finish_reason':finish, 'step_wall_seconds':times,
            'generation_wall_seconds':now()-started}


def worker(args):
    # This private mode is reachable only with explicit --run-gpu and inherited lock FD.
    if not args.run_gpu or args.lock_fd is None:
        raise ValueError('worker requires explicit GPU mode and inherited GPU lease')
    if args.under_gdb:
        # GDB can give its inferior a separate process group. Join the supervisor's
        # GDB group before touching GPU state, so hard timeout kills both.
        os.setpgid(0, os.getppid())
    owned, expected = os.fstat(args.lock_fd), args.gpu_lock.stat()
    if (owned.st_dev,owned.st_ino)!=(expected.st_dev,expected.st_ino):
        raise ValueError('inherited lease is not the GPU suite lock')
    fcntl.flock(args.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record = json.loads(args.prepared.read_text())
    if file_hash(record['catalog']) != record['catalog_sha256']:
        raise ValueError('catalog changed since prompt audit')
    dataset, data_hash = screen.load_cases(record['cases_file'])
    if data_hash != record['dataset_sha256']:
        raise ValueError('dataset changed')
    root = Path(record['runtime_root'])
    for rel, expected in record['official_assets'].items():
        if file_hash(Path(record['source_root'])/rel) != expected:
            raise ValueError('official asset changed: ' + rel)
    for rel,expected in record['runtime_files'].items():
        if file_hash(root/rel)!=expected:raise ValueError('reference runtime source changed: '+rel)
    if file_hash(root/'build/libds41_native_ffi.so')!=record['runtime_native_library_sha256']:
        raise ValueError('reference native library changed')
    sys.path.insert(0, str(root/'python'))
    import torch
    from ds41_model import TargetRuntime
    index = next(i for i,r in enumerate(record['cases']) if r['id'] == args.worker_case)
    row, case = record['cases'][index], dataset['cases'][index]
    started = time.monotonic()
    runtime = TargetRuntime(record['catalog'], max_context=512, expert_budget=args.expert_gib << 30,
                            native_linear_kernel='reference', mtp=False,
                            progress=lambda text:print(text,flush=True))
    try:
        if runtime.checkpoint.metadata['source_identity'] != record['source_identity']:
            raise ValueError('runtime source identity mismatch')
        if runtime.tokenizer.encode(row['rendered_prompt'],add_special_tokens=False) != row['prompt_token_ids']:
            raise ValueError('loaded runtime tokenizer disagrees with audited prompt')
        runtime.reset()
        identity = {'source_identity':record['source_identity'], 'source_precision':SOURCE_PRECISION,
            'runtime_files':record['runtime_files'],'runtime_native_library_sha256':record['runtime_native_library_sha256'],
            'torch':torch.__version__, 'hip':torch.version.hip,
            'runtime_options':{'max_context':512,'expert_budget':args.expert_gib<<30,'native_linear_kernel':'reference','mtp':False},
            'catalog_sha256':record['catalog_sha256']}
        def step(ids, position):
            with torch.inference_mode():
                _, logits, _ = runtime.forward(torch.tensor([ids],device='cuda',dtype=torch.long),position)
                values=logits.detach().float().reshape(-1)
                if not torch.isfinite(values).all().item():raise ValueError('nonfinite reference logits')
                result=int(values.argmax().item());torch.cuda.synchronize();return result
        def emit(progress):
            atomic_json(args.output/f'{case["id"]}.partial.json',dict(id=case['id'],dataset_sha256=data_hash,
                identity=identity,prompt=row,**progress))
        generated = generate(row['prompt_token_ids'],step,
            lambda ids:runtime.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            record['stop_token_ids'],record['max_output_tokens'],emit)
        evaluation = (screen.score(generated['answer'],case['expected']) if generated['finish_reason']=='stop'
                      else {'status':'unscored','reason':'output_token_limit_reached'})
        atomic_json(args.output/f'{case["id"]}.json',dict(id=case['id'],dataset_sha256=data_hash,
            identity=identity,prompt=row,evaluation=evaluation,total_wall_seconds=time.monotonic()-started,**generated))
    finally:
        runtime.close()


def gdb_command(command):
    return ['gdb','--batch','--return-child-result',
            '-iex','set auto-solib-add off','-iex','set debuginfod enabled off',
            '-ex','set pagination off','-ex','set confirm off','-ex','set startup-with-shell off',
            '-ex','handle SIGTERM nostop noprint pass','-ex','handle SIGALRM nostop noprint pass',
            '-ex','run','-ex','python if gdb.selected_inferior().pid: gdb.execute("sharedlibrary"); gdb.execute("thread apply all bt 32")',
            '--args']+command


def supervise(command, log, timeout, pass_fds=()):
    """Hard process-group deadline, including runtime construction and GPU waits."""
    with Path(log).open('ab') as stream:
        child = subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=pass_fds)
        try:
            return child.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
            return child.returncode, True
        except BaseException:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise


def export(args):
    record = json.loads(args.prepared.read_text());dataset,data_hash=screen.load_cases(record['cases_file'])
    if record['dataset_sha256'] != data_hash or file_hash(__file__) != record['exporter_sha256']:
        raise ValueError('prepared dataset/exporter changed; prepare a new audit')
    args.output.mkdir(parents=True,exist_ok=True)
    audit_hash=file_hash(args.prepared);manifest=args.output/'audit.json'
    run_identity={'prepared_sha256':audit_hash,'expert_gib':args.expert_gib,'debugger':args.debugger}
    if manifest.exists():
        if json.loads(manifest.read_text()) != run_identity:
            raise ValueError('resume audit identity mismatch')
    else:atomic_json(manifest,run_identity)
    # Fail fast rather than queue a GPU probe behind an active model server.
    with args.gpu_lock.open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for case in dataset['cases']:
            result=args.output/f'{case["id"]}.json'
            if result.exists():
                saved=json.loads(result.read_text())
                if saved.get('dataset_sha256') != data_hash or saved.get('id') != case['id']:
                    raise ValueError('case dataset/identity mismatch')
                if not args.retry_unscored or saved.get('evaluation',{}).get('status')!='unscored':
                    continue
                result.rename(result.with_name(result.name+'.attempt-'+str(time.time_ns())))
            partial=args.output/f'{case["id"]}.partial.json'
            if partial.exists():
                partial.rename(partial.with_name(partial.name+'.attempt-'+str(time.time_ns())))
            command=[sys.executable,str(Path(__file__).resolve()),'--run-gpu','--prepared',str(args.prepared.resolve()),
                '--output',str(args.output.resolve()),'--worker-case',case['id'],'--lock-fd',str(lease.fileno()),
                '--expert-gib',str(args.expert_gib),'--gpu-lock',str(args.gpu_lock.resolve())]
            if args.debugger=='gdb':
                command += ['--under-gdb']
                command=gdb_command(command)
            code,timed_out=supervise(command,args.output/f'{case["id"]}.log',600,(lease.fileno(),))
            if not result.exists():
                atomic_json(result,{'id':case['id'],'dataset_sha256':data_hash,'answer':None,
                    'finish_reason':'deadline' if timed_out else 'runtime_error','exit_code':code,
                    'evaluation':{'status':'unscored','reason':'600_second_deadline' if timed_out else 'runtime_error'}})
            elif code!=0 or timed_out:
                failed=json.loads(result.read_text());failed['partial_answer']=failed.get('answer');failed['answer']=None
                failed.update(exit_code=code,finish_reason='deadline' if timed_out else 'runtime_error',
                    evaluation={'status':'unscored','reason':'600_second_deadline' if timed_out else 'runtime_cleanup_error'})
                atomic_json(result,failed)
            rows=[json.loads((args.output/f'{c["id"]}.json').read_text()) for c in dataset['cases'] if (args.output/f'{c["id"]}.json').exists()]
            atomic_json(args.output/'answers.json',{'schema':1,'dataset_sha256':data_hash,
                'prepared_sha256':audit_hash,'complete':len(rows)==len(dataset['cases']),
                'identity':{'source_identity':record['source_identity'],'source_precision':SOURCE_PRECISION,
                            'scope':'Per-case actual runtime identity in each case; no durable model approval'},
                'cases':rows,'totals':screen.totals(rows)})
            print(case['id'],json.loads(result.read_text())['evaluation'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-gpu',action='store_true')
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--catalog',type=Path)
    p.add_argument('--runtime-root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--cases',type=Path,default=Path(__file__).with_name('cases.json'))
    p.add_argument('--native-helper',type=Path)
    p.add_argument('--native-root',type=Path)
    p.add_argument('--native-gguf',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--gpu-lock',type=Path,default=Path('/home/llm-server/llm-lab/run/suite.lock'))
    p.add_argument('--expert-gib',type=int,default=96)
    p.add_argument('--retry-unscored',action='store_true',help='Retry only unscored cases; archive previous attempts')
    p.add_argument('--debugger',choices=('gdb','none'),default='gdb')
    p.add_argument('--under-gdb',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--worker-case',help=argparse.SUPPRESS)
    p.add_argument('--lock-fd',type=int,help=argparse.SUPPRESS)
    args=p.parse_args()
    if not 1<=args.expert_gib<=128:p.error('expert budget must be1..128GiB')
    if args.worker_case:worker(args)
    elif args.run_gpu:
        signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(InterruptedError('export cancelled')))
        if not args.output:p.error('--run-gpu requires --output')
        export(args)
    else:
        if not all((args.catalog,args.native_helper,args.native_root,args.native_gguf)):
            p.error('CPU preparation requires --catalog --native-helper --native-root --native-gguf')
        prepare(args)

if __name__=='__main__':main()
