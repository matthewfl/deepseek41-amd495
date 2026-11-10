#!/usr/bin/env python3
"""Reviewed fixed-slot UMC runner. GPU children always execute as llm-server."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import pwd
import selectors
import signal
import struct
import subprocess
import sys
import time
from probe_umc_response import Device, ENABLE, CONTROL_BASE, COUNTER_BASE, check_target

MODES = ('all', 'read', 'write')
SLOTS = tuple(4*u+m for u in range(16) for m in range(3))
ALLOWED_ADDRESSES = frozenset(base+2*i for base in (CONTROL_BASE, COUNTER_BASE) for i in SLOTS)
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)

class Stopped(Exception): pass

class CounterOwner:
    def __init__(self, device):
        self.device=device; self.saved={}; self.touched=set(); self.enabled=False
        self.restoration={'needed':False,'verified':False,'errors':[]}
    def save(self):
        controls=[self.device.read(CONTROL_BASE+2*i) for i in range(64)]
        if any(c&ENABLE for c in controls): raise RuntimeError('An existing UMC slot is enabled; refusing writes')
        self.saved={i:(controls[i],self.device.read(COUNTER_BASE+2*i)) for i in SLOTS}
    def write(self,address,value,phase):
        if address not in ALLOWED_ADDRESSES: raise RuntimeError('Address outside fixed48-slot whitelist')
        self.device.write(address,value,phase)
    def start(self):
        if self.enabled or len(self.saved)!=48: raise RuntimeError('Counter ownership/state invalid')
        for i in SLOTS:
            self.touched.add(i)  # A failed pwrite may have had a side effect.
            self.write(COUNTER_BASE+2*i,0,'phase_reset')
            self.write(CONTROL_BASE+2*i,ENABLE|0x0a|((i%4)<<8),'phase_enable_CAS')
        self.enabled=True
    def snapshot(self):
        if not self.enabled: raise RuntimeError('Snapshot requires enabled counters')
        rows=[]; begin=time.monotonic_ns()
        for i in SLOTS:
            a=time.monotonic_ns(); value=self.device.read(COUNTER_BASE+2*i); z=time.monotonic_ns()
            rows.append({'umc':i//4,'mode':MODES[i%4],'slot':i,'address':hex(COUNTER_BASE+2*i),
                         'value':value,'read_begin_ns':a,'read_end_ns':z})
        return {'begin_ns':begin,'end_ns':time.monotonic_ns(),'registers':rows}
    def stop(self):
        for i in SLOTS: self.write(CONTROL_BASE+2*i,0,'phase_disable')
        self.enabled=False
    def restore(self):
        previous_mask=signal.pthread_sigmask(signal.SIG_BLOCK,set(SIGNALS))
        handlers={s:signal.signal(s,signal.SIG_IGN) for s in SIGNALS}
        signal.setitimer(signal.ITIMER_REAL,0)
        errors=[]; slots=sorted(self.touched)
        try:
            for i in slots:
                try:self.write(CONTROL_BASE+2*i,0,'restore_disable')
                except BaseException as e:errors.append(f'disable slot{i}: {e}')
            for i in slots:
                ctl,ctr=self.saved[i]
                for address,value,phase in ((COUNTER_BASE+2*i,ctr,'restore_counter'),(CONTROL_BASE+2*i,ctl,'restore_control')):
                    try:self.write(address,value,phase)
                    except BaseException as e:errors.append(f'{phase} slot{i}: {e}')
            for i in slots:
                ctl,ctr=self.saved[i]
                try:
                    if self.device.read(CONTROL_BASE+2*i)!=ctl or self.device.read(COUNTER_BASE+2*i)!=ctr:
                        raise RuntimeError('Restored value mismatch')
                except BaseException as e:errors.append(f'verify slot{i}: {e}')
            self.restoration={'needed':bool(slots),'slots':slots,'verified':not errors,'errors':errors}
            self.enabled=False
        finally:
            # Pending termination is discarded while handlers ignore it, after state restoration.
            signal.pthread_sigmask(signal.SIG_SETMASK,previous_mask)
            for s,handler in handlers.items():signal.signal(s,handler)
        return self.restoration

def phase_receipt(ready,start,done,end):
    if len(start['registers'])!=48 or len(end['registers'])!=48:raise RuntimeError('Expected48 counter values')
    delta=[]
    for a,b in zip(start['registers'],end['registers']):
        if any(a[k]!=b[k] for k in ('slot','umc','mode','address')) or b['value']<a['value']:
            raise RuntimeError('Counter identity changed or nonmonotonic count; no wrap assumption')
        delta.append({k:a[k] for k in ('slot','umc','mode')}|{'value':b['value']-a['value']})
    return {'phase':ready['phase'],'READY':ready,'start_snapshot':start,'DONE':done,
            'end_snapshot':end,'delta':delta,'window_common_lower_ns':end['begin_ns']-start['end_ns'],
            'window_outer_upper_ns':end['end_ns']-start['begin_ns']}

def verify_pins(pins):
    if not pins:raise ValueError('A frozen nonempty pin map is required')
    for name,expected in pins.items():
        path=pathlib.Path(name)
        if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Pin mismatch: '+name)

def identity():
    user=pwd.getpwnam('llm-server')
    if user.pw_uid!=1001 or user.pw_gid!=1001:raise RuntimeError('Expected llm-server UID/GID1001')
    groups=sorted(set(os.getgrouplist(user.pw_name,user.pw_gid)))
    if 0 in groups:raise RuntimeError('Refusing a root supplementary group')
    return user,groups

def child_credentials(pid,groups):
    text=pathlib.Path(f'/proc/{pid}/status').read_text()
    fields=dict(line.split(':',1) for line in text.splitlines() if ':' in line)
    uids=[int(x) for x in fields['Uid'].split()]; gids=[int(x) for x in fields['Gid'].split()]
    actual_groups=sorted(int(x) for x in fields['Groups'].split())
    if uids!=[1001]*4 or gids!=[1001]*4 or actual_groups!=groups:
        raise RuntimeError('GPU child credential mismatch')
    for field in ('CapEff','CapPrm','CapAmb'):
        if int(fields.get(field,'0'),16):raise RuntimeError('GPU child retained capabilities')
    inherited=[]
    for fd in pathlib.Path(f'/proc/{pid}/fd').iterdir():
        try:target=os.readlink(fd)
        except FileNotFoundError:continue
        if '/dev/cpu/' in target and target.endswith('/msr'):inherited.append(target)
    if inherited:raise RuntimeError('GPU child inherited an MSR descriptor')
    return {'uids':uids,'gids':gids,'groups':actual_groups,'MSR_fds_inherited':False,
            'CapEff':fields.get('CapEff'),'CapPrm':fields.get('CapPrm'),'CapAmb':fields.get('CapAmb')}

def child_loaded_maps(pid,required):
    """Exact expected real paths, inode/device identity and bytes; no basename substitution."""
    text=pathlib.Path(f'/proc/{pid}/maps').read_text()
    rows=[]
    for line in text.splitlines():
        fields=line.split(None,5)
        if len(fields)!=6 or not fields[5].startswith('/'):continue
        address,perms,offset,device,inode,path=fields
        rows.append({'range':address,'perms':perms,'offset':offset,'device':device,
                     'inode':int(inode),'path':path})
    result={'raw_proc_maps':text,'required':[]}
    for name,expected in required.items():
        path=pathlib.Path(name)
        if not path.is_absolute() or str(path.resolve(strict=True))!=name:
            raise ValueError('required_maps keys must be exact existing real paths: '+name)
        matches=[r for r in rows if r['path']==name]
        if not matches:raise RuntimeError('Required DSO is not actually mapped: '+name)
        stat=path.stat()
        for row in matches:
            major,minor=(int(v,16) for v in row['device'].split(':'))
            if row['inode']!=stat.st_ino or os.makedev(major,minor)!=stat.st_dev:
                raise RuntimeError('Mapped DSO inode/device differs from pinned file: '+name)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=expected:raise RuntimeError('Mapped DSO hash mismatch: '+name)
        # Another version of the same library would make the implementation ambiguous.
        family=path.name.split('.so')[0]+'.so'
        alternatives={r['path'] for r in rows if pathlib.Path(r['path']).name.split('.so')[0]+'.so'==family and r['path']!=name}
        if alternatives:raise RuntimeError('Unexpected alternate mapped DSO for '+name+': '+repr(sorted(alternatives)))
        result['required'].append({'expected_realpath':name,'expected_sha256':expected,
                                   'actual_sha256':digest,'mappings':matches})
    return result

class Child:
    def __init__(self,job,log_path):
        # main tracks __new__ before construction; cleanup must work after any early failure.
        self.process=None;self.selector=None;self.log=None;self.finished=False
        self.buffer=b'';self.total_output=0;self.history=[]
        verify_pins(job['pins'])
        if not job.get('argv') or not pathlib.Path(job['argv'][0]).is_absolute() or job['argv'][0] not in job['pins']:
            raise ValueError('Absolute pinned executable required')
        self.user,self.groups=identity()
        def demote():
            os.setgroups(self.groups);os.setgid(self.user.pw_gid);os.setuid(self.user.pw_uid)
        env={'HOME':self.user.pw_dir,'USER':'llm-server','LOGNAME':'llm-server','PATH':'/usr/bin:/bin','LANG':'C'}
        env.update(job.get('environment',{}))
        self.log=log_path.open('xb')
        self.process=subprocess.Popen(job['argv'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
                                      env=env,preexec_fn=demote,start_new_session=True,close_fds=True)
        self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
        self.buffer=b'';self.total_output=0;self.history=[]
    def receive(self,kind,phase,timeout):
        deadline=time.monotonic()+timeout
        while b'\n' not in self.buffer:
            left=deadline-time.monotonic()
            if left<=0:raise TimeoutError(f'Waiting for {kind}/{phase}')
            if not self.selector.select(min(left,.2)):continue
            chunk=os.read(self.process.stdout.fileno(),65536)
            if not chunk:raise RuntimeError(f'Abnormal child exit/EOF waiting for {kind}/{phase}; code{self.process.poll()}')
            self.buffer+=chunk;self.total_output+=len(chunk)
            if len(self.buffer)>131072 or self.total_output>4194304:raise RuntimeError('Child protocol output limit')
        line,self.buffer=self.buffer.split(b'\n',1)
        message=json.loads(line)
        if not isinstance(message,dict) or message.get('type')!=kind or (phase is not None and message.get('phase')!=phase):
            raise RuntimeError(f'Unexpected protocol message waiting for {kind}/{phase}: {message}')
        self.history.append(message)
        if kind=='DONE':
            t=message.get('gpu_ms')
            if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or t<0:
                raise ValueError('DONE requires finite nonnegative GPU event milliseconds')
        return message
    def send(self,kind,phase):
        self.process.stdin.write((json.dumps({'type':kind,'phase':phase})+'\n').encode());self.process.stdin.flush()
    def finish(self,timeout):
        self.process.stdin.close()
        code=self.process.wait(timeout=timeout)
        if code!=0:raise RuntimeError('Child exited nonzero: '+str(code))
        os.set_blocking(self.process.stdout.fileno(),False)
        try:extra=os.read(self.process.stdout.fileno(),131072)
        except BlockingIOError:raise RuntimeError('Protocol pipe remained open after child exit')
        if self.buffer.strip() or extra.strip():raise RuntimeError('Extra protocol output after PASS')
        self.finished=True
        self.selector.close();self.log.close()
        return code
    def cleanup(self):
        # Called only AFTER counter restoration, even on protocol or watchdog failure.
        if self.process is None or self.finished:
            if self.selector is not None:self.selector.close()
            if self.log is not None:self.log.close()
            return
        try:os.killpg(self.process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:os.killpg(self.process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            self.process.wait(timeout=3)
        if self.selector is not None:self.selector.close()
        self.log.close()

def run_job(job,owner,child_factory,credential_check=None,result=None):
    if credential_check is None:credential_check=child_credentials
    if result is None:result={'name':job['name'],'phases':[]}
    child=child_factory(job)
    result.update(child_pid=child.process.pid,protocol_history=child.history)
    credentials_checked=False
    for spec in job['phases']:
        phase=spec['name']
        ready=child.receive('READY',phase,job['startup_timeout_s'])
        if not credentials_checked:
            result['credentials']=credential_check(child.process.pid,child.groups)
            if job.get('required_maps'):result['loaded_maps']=child_loaded_maps(child.process.pid,job['required_maps'])
            credentials_checked=True
        partial={'phase':phase,'READY':ready};result['phases'].append(partial)
        owner.start()
        start=owner.snapshot();partial['start_snapshot']=start
        child.send('GO',phase)
        done=child.receive('DONE',phase,spec['timeout_s']);partial['DONE']=done
        end=owner.snapshot()  # Snapshot BEFORE disable writes or journal fsync overhead.
        partial['end_snapshot']=end
        partial.update(phase_receipt(ready,start,done,end))
        owner.stop()
        child.send('ACK',phase)
    result['PASS']=child.receive('PASS',None,job['exit_timeout_s'])
    for key,expected in job.get('required_pass',{}).items():
        if key not in result['PASS'] or type(result['PASS'][key]) is not type(expected) or result['PASS'][key]!=expected:
            raise RuntimeError('Final numerical/ownership PASS field mismatch: '+key)
    result['exitcode']=child.finish(job['exit_timeout_s'])
    verify_pins(job['pins'])
    return result

def validate_plan(plan):
    if not plan.get('jobs') or plan['jobs'][0]['name']!='calibration':raise ValueError('Calibration job must be first')
    names=set()
    for job in plan['jobs']:
        if not job['name'].replace('_','').replace('-','').isalnum() or job['name'] in names:raise ValueError('Invalid/duplicate job name')
        names.add(job['name'])
        for key in ('startup_timeout_s','exit_timeout_s'):
            if not 0<float(job[key])<=120:raise ValueError('Invalid bounded job timeout')
        maps=job.get('required_maps',{})
        if not isinstance(maps,dict):raise ValueError('required_maps must be a realpath-to-hash map')
        resolved_pins={str(pathlib.Path(k).resolve()):v for k,v in job['pins'].items()}
        if any(resolved_pins.get(k)!=v for k,v in maps.items()):raise ValueError('Every required_maps entry must also be pinned')
        if not isinstance(job.get('required_pass'),dict) or not job['required_pass']:raise ValueError('A frozen nonempty required_pass oracle map is required')
        phases=job.get('phases',[])
        if not phases or len(phases)>32 or len({p['name'] for p in phases})!=len(phases):raise ValueError('Invalid phases')
        for phase in phases:
            if not 0<float(phase['timeout_s'])<=60:raise ValueError('Invalid bounded phase timeout')
    if not 0<float(plan['total_timeout_s'])<=600:raise ValueError('Invalid total timeout')
    verify_pins(plan['pins'])
    required_sources = [pathlib.Path(__file__).resolve(), pathlib.Path(__file__).resolve().with_name('probe_umc_response.py'), pathlib.Path(__file__).resolve().with_name('probe_umc_msr_readonly.py')]
    if any(str(path) not in plan['pins'] for path in required_sources):raise ValueError('Runner and MSR helper sources must be pinned')
    if plan['gate_source'] not in plan['pins']:raise ValueError('Calibration gate source must be pinned')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',type=pathlib.Path,required=True)
    ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--run',action='store_true',required=True)
    args=ap.parse_args();plan=json.loads(args.plan.read_text());validate_plan(plan)
    report={'schema':1,'scope':'Raw per-UMC CAS counts; no byte conversion without calibration qualification',
            'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),'jobs':[],'status':'not_started'}
    children=[];owner=None;fd=lock=None;output=journal=None
    old_handlers={s:signal.signal(s,lambda signum,frame:(_ for _ in ()).throw(Stopped(str(signum)))) for s in SIGNALS}
    signal.setitimer(signal.ITIMER_REAL,plan['total_timeout_s'])
    try:
        output=args.output.open('x');journal=pathlib.Path(str(args.output)+'.writes.jsonl').open('x')
        report['cpu0']=check_target()
        lock=os.open('/home/llm-server/.cache/ds41-gpu.lock',os.O_RDONLY|os.O_CLOEXEC)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd=os.open('/dev/cpu/0/msr',os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
        device=Device(fd,journal);owner=CounterOwner(device);owner.save()
        spec=importlib.util.spec_from_file_location('reviewed_umc_gate',plan['gate_source'])
        gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
        def launch(job):
            child=Child.__new__(Child);children.append(child)
            child.__init__(job,pathlib.Path(str(args.output)+'.'+job['name']+'.stderr.log'))
            return child
        for index,job in enumerate(plan['jobs']):
            result={'name':job['name'],'phases':[]};report['jobs'].append(result)
            run_job(job,owner,launch,result=result)
            if index==0:
                report['calibration_gate']=gate.check_calibration(result)
                if report['calibration_gate'].get('pass') is not True:raise RuntimeError('Calibration gate failed; later jobs not launched')
        verify_pins(plan['pins'])
        report['status']='completed'
    except BaseException as exc:
        report.update(status='terminal_failure',error={'type':type(exc).__name__,'message':str(exc)})
    finally:
        # Do not release lock or terminate the GPU child before counter restoration.
        blocked=signal.pthread_sigmask(signal.SIG_BLOCK,set(SIGNALS))
        signal.setitimer(signal.ITIMER_REAL,0)
        if owner is not None:report['restoration']=owner.restore()
        if owner is not None and (not owner.restoration['verified']):report['status']='RESTORATION_FAILED_requires_review'
        for child in children:
            try:child.cleanup()
            except BaseException as exc:report.setdefault('cleanup_errors',[]).append(str(exc))
        if report.get('cleanup_errors'):report['status']='terminal_failure_child_cleanup'
        if owner is not None:
            report['journal_errors']=owner.device.journal_errors
            if report['journal_errors']:report['status']='terminal_failure_journal_error'
        if fd is not None:os.close(fd)
        if lock is not None:os.close(lock)
        if journal is not None:journal.close()
        if output is not None:json.dump(report,output,indent=2);output.write('\n');output.close()
        for s,handler in old_handlers.items():signal.signal(s,handler)
        signal.pthread_sigmask(signal.SIG_SETMASK,blocked)
    print(report['status'],args.output)
    return 0 if report['status']=='completed' else 2

if __name__=='__main__':sys.exit(main())
