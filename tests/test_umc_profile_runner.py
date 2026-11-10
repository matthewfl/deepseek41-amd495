"""Pure CPU mock suite. No MSR device, subprocess or GPU is opened."""
import io
import hashlib
import json
import pathlib
import signal
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
import run_umc_profile as p

class FakeDevice:
    def __init__(self,fail_phase=None):
        self.values={p.CONTROL_BASE+2*i:0 for i in range(64)}
        self.values.update({p.COUNTER_BASE+2*i:100+i for i in range(64)})
        self.original=self.values.copy();self.writes=[];self.failed=False;self.fail_phase=fail_phase
        self.journal_errors=[]
    def read(self,address):return self.values[address]
    def write(self,address,value,phase):
        self.writes.append((address,value,phase));self.values[address]=value
        if phase==self.fail_phase and not self.failed:
            self.failed=True;raise OSError('partial write fault')
    def increment(self):
        for i in p.SLOTS:self.values[p.COUNTER_BASE+2*i]+=(10,6,4)[i%4]

class FakeChild:
    failure=None;device=None;events=None;last=None
    def __init__(self,job,*_):
        self.process=types.SimpleNamespace(pid=12345);self.groups=[1001];self.history=[];self.job=job
        self.finished=False;FakeChild.last=self
    def receive(self,kind,phase,timeout):
        if FakeChild.failure==kind:raise RuntimeError('Abnormal child/protocol '+kind)
        if kind=='DONE':
            if FakeChild.failure=='signal':raise p.Stopped('SIGTERM')
            if FakeChild.failure=='timeout':raise TimeoutError('phase watchdog')
            FakeChild.device.increment()
        result={'type':kind,'phase':phase,'gpu_ms':1000,'checks_passed':True}
        self.history.append(result);return result
    def send(self,kind,phase):
        FakeChild.events.append(kind)
        if FakeChild.failure==kind:raise BrokenPipeError(kind)
    def finish(self,timeout):
        if FakeChild.failure=='exit':raise RuntimeError('child exit3')
        self.finished=True;return 0
    def cleanup(self):
        FakeChild.events.append('cleanup')
        if FakeChild.device.values!=FakeChild.device.original:raise AssertionError('Cleanup preceded restoration')

class Tests(unittest.TestCase):
    def test_all64_busy_slots_reject_without_writes(self):
        for slot in range(64):
            d=FakeDevice();d.values[p.CONTROL_BASE+2*slot]=p.ENABLE;o=p.CounterOwner(d)
            with self.assertRaises(RuntimeError):o.save()
            self.assertFalse(d.writes)
    def test_exact48_program_and_restore(self):
        d=FakeDevice();o=p.CounterOwner(d);o.save();o.start();a=o.snapshot();d.increment();z=o.snapshot();o.stop()
        r=p.phase_receipt({'phase':'x'},a,{'gpu_ms':1},z)
        self.assertEqual(len(r['delta']),48);self.assertGreaterEqual(r['window_outer_upper_ns'],r['window_common_lower_ns'])
        self.assertEqual({value for _,value,phase in d.writes if phase=='phase_enable_CAS'},
                         {0x8000000a,0x8000010a,0x8000020a})
        self.assertTrue(o.restore()['verified']);self.assertEqual(d.values,d.original)
        self.assertTrue(all(addr in p.ALLOWED_ADDRESSES for addr,_,_ in d.writes))
    def test_partial_programming_restore_touched_only(self):
        for phase in ('phase_reset','phase_enable_CAS'):
            d=FakeDevice(phase);o=p.CounterOwner(d);o.save()
            with self.assertRaises(OSError):o.start()
            self.assertTrue(o.restore()['verified']);self.assertEqual(d.values,d.original)
            self.assertEqual(o.restoration['slots'],[0])
    def test_restore_continues_after_every_failure_class(self):
        for phase in ('restore_disable','restore_counter','restore_control'):
            d=FakeDevice(phase);o=p.CounterOwner(d);o.save();o.start()
            self.assertFalse(o.restore()['verified'])
            self.assertEqual({addr for addr,_,kind in d.writes if kind=='restore_control'},
                             {p.CONTROL_BASE+2*i for i in p.SLOTS})
    def test_actual_signals_restore(self):
        for sig in p.SIGNALS:
            def fail(signum,frame):raise p.Stopped(str(signum))
            old=signal.signal(sig,fail);d=FakeDevice();o=p.CounterOwner(d);o.save()
            try:
                o.start()
                with self.assertRaises(p.Stopped):signal.raise_signal(sig)
            finally:
                self.assertTrue(o.restore()['verified']);signal.signal(sig,old)
            self.assertEqual(d.values,d.original)
    def test_snapshot_failure_restores(self):
        d=FakeDevice();o=p.CounterOwner(d);o.save();o.start();original=d.read
        def bad(_):raise OSError('snapshot fail')
        d.read=bad
        with self.assertRaises(OSError):o.snapshot()
        d.read=original;self.assertTrue(o.restore()['verified']);self.assertEqual(d.values,d.original)
    def test_nonmonotonic_rejected(self):
        d=FakeDevice();o=p.CounterOwner(d);o.save();o.start();a=o.snapshot();z=o.snapshot()
        a['registers'][0]['value']=10
        with self.assertRaises(RuntimeError):p.phase_receipt({'phase':'x'},a,{},z)
        o.restore()
    def test_no_root_credentials_or_MSR_descriptor_allowed(self):
        text='Uid:\t0 0 0 0\nGid:\t0 0 0 0\nGroups:\t1001\n'
        with patch.object(pathlib.Path,'read_text',return_value=text):
            with self.assertRaises(RuntimeError):p.child_credentials(123,[1001])
        text='Uid:\t1001 1001 1001 1001\nGid:\t1001 1001 1001 1001\nGroups:\t1001\nCapEff:\t0\nCapPrm:\t0\nCapAmb:\t0\n'
        with patch.object(pathlib.Path,'read_text',return_value=text),patch.object(pathlib.Path,'iterdir',return_value=[pathlib.Path('fd3')]),patch.object(p.os,'readlink',return_value='/dev/cpu/0/msr'):
            with self.assertRaises(RuntimeError):p.child_credentials(123,[1001])
    def test_protocol_success_and_partial_failure_receipts(self):
        job={'name':'calibration','phases':[{'name':'x','timeout_s':1}], 'startup_timeout_s':1,'exit_timeout_s':1,'pins':{'ignored':'x'}}
        for failure in (None,'READY','GO','DONE','ACK','PASS','exit','signal','timeout'):
            d=FakeDevice();o=p.CounterOwner(d);o.save();FakeChild.device=d;FakeChild.failure=failure;FakeChild.events=[]
            result={'name':'calibration','phases':[]}
            with patch.object(p,'verify_pins'):
                try:p.run_job(job,o,FakeChild,credential_check=lambda *_:{'ok':True},result=result)
                except (RuntimeError,BrokenPipeError,TimeoutError,p.Stopped):self.assertIsNotNone(failure)
                else:self.assertIsNone(failure)
                finally:
                    o.restore()
                    if FakeChild.last is not None:FakeChild.last.cleanup()
            self.assertEqual(d.values,d.original)
            if failure not in ('READY',):self.assertEqual(len(result['phases']),1)
    def test_main_restores_before_cleanup_and_gate_stops_later_jobs(self):
        for failure,gate_pass in ((None,True),('DONE',True),(None,False)):
            with tempfile.TemporaryDirectory() as directory:
                root=pathlib.Path(directory);gate=root/'gate.py'
                gate.write_text('def check_calibration(job):return {"pass":'+repr(gate_pass)+'}\n')
                sources=[pathlib.Path(p.__file__).resolve(),pathlib.Path(p.__file__).resolve().with_name('probe_umc_response.py'),pathlib.Path(p.__file__).resolve().with_name('probe_umc_msr_readonly.py'),gate]
                pins={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
                job={'name':'calibration','required_pass':{'checks_passed':True},'argv':[str(gate)],'pins':{str(gate):pins[str(gate)]},'phases':[{'name':'x','timeout_s':1}],'startup_timeout_s':1,'exit_timeout_s':1}
                second=dict(job,name='stage')
                plan={'pins':pins,'gate_source':str(gate),'total_timeout_s':60,'jobs':[job,second]}
                config=root/'plan.json';config.write_text(json.dumps(plan));output=root/'output.json'
                d=FakeDevice();FakeChild.device=d;FakeChild.failure=failure;FakeChild.events=[]
                original_open=p.os.open;original_close=p.os.close
                def safe_open(path,*args):
                    if str(path)=='/dev/cpu/0/msr':return 900042
                    if str(path)=='/home/llm-server/.cache/ds41-gpu.lock':return 900043
                    return original_open(path,*args)
                def safe_close(fd):
                    if fd not in (900042,900043):return original_close(fd)
                with patch.object(p.sys,'argv',['runner','--plan',str(config),'--output',str(output),'--run']),patch.object(p,'check_target',return_value=p.__dict__.get('TARGET',{})),patch.object(p,'Child',FakeChild),patch.object(p,'Device',return_value=d),patch.object(p,'child_credentials',return_value={'mocked':True}),patch.object(p.os,'open',side_effect=safe_open),patch.object(p.os,'close',side_effect=safe_close),patch.object(p.fcntl,'flock') as lock,patch('builtins.print'):
                    result=p.main()
                    self.assertTrue(lock.call_args.args[1] & p.fcntl.LOCK_NB)
                report=json.loads(output.read_text());self.assertTrue(report['restoration']['verified'])
                self.assertEqual(d.values,d.original)
                self.assertEqual(result,0 if failure is None and gate_pass else 2)
                self.assertEqual(len(report['jobs']),2 if failure is None and gate_pass else 1)
                self.assertIn('cleanup',FakeChild.events)
    def test_early_child_constructor_failures_cleanup(self):
        for failure in ('pins','identity'):
            child=p.Child.__new__(p.Child)
            with patch.object(p,'verify_pins',side_effect=ValueError('bad pins') if failure=='pins' else None),patch.object(p,'identity',side_effect=RuntimeError('bad identity')),patch.object(p.subprocess,'Popen') as spawn:
                with self.assertRaises((ValueError,RuntimeError)):
                    child.__init__({'pins':{'/fixture':'x'},'argv':['/fixture']},pathlib.Path('/unused'))
                child.cleanup()
                spawn.assert_not_called()
            self.assertIsNone(child.process);self.assertIsNone(child.selector);self.assertIsNone(child.log)
    def test_exact_mapped_DSO_paths_hashes_and_inodes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);library=root/'libexample.so.1';library.write_bytes(b'known DSO')
            digest=hashlib.sha256(library.read_bytes()).hexdigest();stat=library.stat()
            device=f'{p.os.major(stat.st_dev):02x}:{p.os.minor(stat.st_dev):02x}'
            row=f'1000-2000 r-xp 00000000 {device} {stat.st_ino} {library}\n'
            with patch.object(pathlib.Path,'read_text',return_value=row):
                receipt=p.child_loaded_maps(123,{str(library):digest})
                self.assertEqual(receipt['required'][0]['actual_sha256'],digest)
                with self.assertRaises(RuntimeError):p.child_loaded_maps(123,{str(library):'0'*64})
            with patch.object(pathlib.Path,'read_text',return_value=''):
                with self.assertRaises(RuntimeError):p.child_loaded_maps(123,{str(library):digest})
            with patch.object(pathlib.Path,'read_text',return_value=row.replace(str(stat.st_ino),str(stat.st_ino+1))):
                with self.assertRaises(RuntimeError):p.child_loaded_maps(123,{str(library):digest})
            alternate=root/'other'/'libexample.so.9'
            with patch.object(pathlib.Path,'read_text',return_value=row+row.replace(str(library),str(alternate))):
                with self.assertRaises(RuntimeError):p.child_loaded_maps(123,{str(library):digest})
    def test_map_mismatch_precedes_counter_start_and_GO(self):
        job={'name':'calibration','phases':[{'name':'x','timeout_s':1}],'startup_timeout_s':1,'exit_timeout_s':1,'pins':{},'required_maps':{'/libmissing.so':'0'*64}}
        d=FakeDevice();owner=p.CounterOwner(d);owner.save();FakeChild.device=d;FakeChild.failure=None;FakeChild.events=[]
        with patch.object(p,'child_loaded_maps',side_effect=RuntimeError('missing expected DSO')):
            with self.assertRaises(RuntimeError):p.run_job(job,owner,FakeChild,credential_check=lambda *_:{'ok':True})
        self.assertFalse(d.writes);self.assertNotIn('GO',FakeChild.events)
        owner.restore();FakeChild.last.cleanup()
    def test_child_done_validation_and_wrong_order(self):
        # Exercise actual JSON decoder without opening subprocesses or sockets.
        child=p.Child.__new__(p.Child);child.history=[];child.total_output=0
        for payload in ({'type':'READY','phase':'wrong'}, {'type':'DONE','phase':'x','gpu_ms':float('nan')}, {'type':'DONE','phase':'x','gpu_ms':True}):
            child.buffer=(json.dumps(payload)+'\n').encode()
            with self.assertRaises((RuntimeError,ValueError)):child.receive('DONE','x',1)

if __name__=='__main__':unittest.main()
