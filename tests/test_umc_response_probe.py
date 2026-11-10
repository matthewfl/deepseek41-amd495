"""CPU-only device mocks: never opens an MSR or allocates the real workload."""
import importlib.util
import pathlib
import signal
import sys
import time
import unittest
from unittest.mock import patch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
import probe_umc_response as p

class Fake:
    def __init__(self, fail_phase=None, read_fail=None, busy=None):
        self.values = {p.CONTROL_BASE+2*i: 0 for i in range(64)}
        self.values.update({p.COUNTER_BASE+2*i: 100+i for i in p.USED})
        if busy is not None: self.values[p.CONTROL_BASE+2*busy] = p.ENABLE
        self.original = self.values.copy(); self.writes = []; self.fail_phase = fail_phase
        self.failed = False; self.read_fail = read_fail
    def read(self, address):
        if self.read_fail == address: raise OSError('read fault')
        return self.values[address]
    def write(self, address, value, phase):
        self.writes.append((address,value,phase)); self.values[address] = value
        if phase == self.fail_phase and not self.failed:
            self.failed = True
            raise OSError('write fault after possible side effect')
    def work(self, deadline):
        for i in p.USED: self.values[p.COUNTER_BASE+2*i] += 7
        return {'checksum': 1}

class ProbeTests(unittest.TestCase):
    def run_probe(self, device, workload=None, deadline=None):
        return p.response(device, workload or device.work, deadline or time.monotonic()+100)
    def test_success(self):
        d=Fake(); before={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGALRM)}
        r=self.run_probe(d); self.assertEqual(r['status'],'response_observed_not_byte_calibrated')
        self.assertTrue(r['restore_verified']); self.assertEqual(d.values,d.original)
        self.assertEqual(before,{s:signal.getsignal(s) for s in before})
        allowed={base+2*i for base in (p.CONTROL_BASE,p.COUNTER_BASE) for i in p.USED}
        self.assertTrue(all(address in allowed for address,_,_ in d.writes))
    def test_busy_every_slot(self):
        for i in range(64):
            d=Fake(busy=i);r=self.run_probe(d);self.assertEqual(r['status'],'terminal_failure');self.assertFalse(d.writes)
    def test_initial_read_failure(self):
        d=Fake(read_fail=p.CONTROL_BASE+126);r=self.run_probe(d);self.assertFalse(d.writes);self.assertFalse(r['writes_attempted'])
    def test_write_failures_restore(self):
        for phase in ('reset_free_slot','enable_CAS_both_directions','stop_measurement'):
            d=Fake(fail_phase=phase);r=self.run_probe(d);self.assertEqual(r['status'],'terminal_failure')
            self.assertTrue(r['restore_verified']);self.assertEqual(d.values,d.original)
    def test_initial_failed_write_touches_only_first_slot(self):
        d=Fake(fail_phase='reset_free_slot');r=self.run_probe(d)
        self.assertEqual(r['restore_slots'],[0])
        self.assertTrue(all(address in (p.CONTROL_BASE,p.COUNTER_BASE) for address,_,_ in d.writes))
    def test_actual_signal_delivery_restores(self):
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGALRM):
            def stop(signum,frame):raise p.ProbeStopped(str(signum))
            old=signal.signal(sig,stop)
            try:
                d=Fake()
                def work(_):signal.raise_signal(sig)
                r=self.run_probe(d,work)
                self.assertEqual(r['status'],'terminal_failure');self.assertTrue(r['restore_verified'])
                self.assertEqual(d.values,d.original)
            finally:signal.signal(sig,old)
    def test_journal_failure_cannot_block_restore(self):
        class BrokenJournal:
            def write(self,*_):raise OSError('disk full')
        d=p.Device(42,BrokenJournal())
        with patch.object(p.os,'pwrite',return_value=8) as write,patch.object(p.sys,'stderr'):
            with self.assertRaises(OSError):d.write(p.CONTROL_BASE,0,'enable_CAS_both_directions')
            write.assert_not_called()
            d.write(p.CONTROL_BASE,0,'restore_disable')
            self.assertEqual(write.call_count,1);self.assertTrue(d.journal_errors)
    def test_no_response_restores(self):
        d=Fake();r=self.run_probe(d,lambda _:{});self.assertEqual(r['status'],'terminal_failure')
        self.assertTrue(r['restore_verified']);self.assertEqual(d.values,d.original)
    def test_workload_errors_and_signals_restore(self):
        for exc in (ValueError('checksum'),TimeoutError('deadline'),p.ProbeStopped('SIGINT'),p.ProbeStopped('SIGTERM'),p.ProbeStopped('SIGALRM')):
            def work(_, error=exc):raise error
            d=Fake();r=self.run_probe(d,work);self.assertEqual(r['status'],'terminal_failure')
            self.assertTrue(r['restore_verified']);self.assertEqual(d.values,d.original)
    def test_restore_errors_never_claim_success(self):
        for phase in ('restore_disable','restore_counter','restore_control'):
            d=Fake(fail_phase=phase);r=self.run_probe(d)
            self.assertEqual(r['status'],'RESTORATION_FAILED_requires_review');self.assertFalse(r['restore_verified'])
    def test_counter_read_fault_after_programming_restores(self):
        d=Fake();original_read=d.read;counts={}
        def read(address):
            counts[address]=counts.get(address,0)+1
            if address==p.COUNTER_BASE and counts[address]==2:raise OSError('postprogram read fault')
            return original_read(address)
        d.read=read;r=self.run_probe(d)
        self.assertEqual(r['status'],'terminal_failure');self.assertTrue(r['restore_verified'])
        self.assertEqual(d.values,d.original)
    def test_restoration_continues_all_slots_after_failure(self):
        d=Fake(fail_phase='restore_disable');r=self.run_probe(d)
        restored={address for address,_,phase in d.writes if phase=='restore_control'}
        self.assertEqual(restored,{p.CONTROL_BASE+2*i for i in p.USED})
        self.assertFalse(r['restore_verified'])
    def test_deadline_before_writes(self):
        d=Fake();r=self.run_probe(d,deadline=time.monotonic()-1);self.assertFalse(d.writes)
    def test_wrong_target_offline(self):
        info='processor : 0\nvendor_id : AuthenticAMD\ncpu family : 26\nmodel : 112\n'
        for texts in ([info.replace('112','113')],[info,'1-31']):
            with patch.object(p.pathlib.Path,'read_text',side_effect=texts):
                with self.assertRaises(ValueError):p.check_target()

if __name__=='__main__':unittest.main()
