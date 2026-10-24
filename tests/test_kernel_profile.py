import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from analyze_kernel_profile import window, summaries, match_summary, analyze
from qualify_speculation import profile_settings

class KernelProfileTest(unittest.TestCase):
    def test_profile_policy(self):
        self.assertEqual(profile_settings('kernels',Path('/sdk')),{'roctx':False,'trace_flag':'--kernel-trace'})
        self.assertTrue(profile_settings('system',Path('/sdk'))['roctx'])
        with self.assertRaises(ValueError): profile_settings('kernels',None)
        with self.assertRaises(ValueError): profile_settings('kernels',None,True)
        self.assertEqual(profile_settings('system',Path('/sdk'),True),
                         {'roctx':True,'trace_flag':'--sys-trace'})
        with self.assertRaises(ValueError): profile_settings('system',None,True)
        self.assertFalse(profile_settings('kernels',Path('/sdk'),True)['roctx'])

    def test_overlap_clipping_and_unknown_rounds(self):
        db=sqlite3.connect(':memory:')
        db.execute('CREATE TABLE kernel(a,b,name)')
        db.executemany('INSERT INTO kernel VALUES(?,?,?)',[(0,12,'gemm'),(8,16,'gemm'),(18,30,'flash_attn')])
        r=window(db,10,20,2)
        self.assertEqual((r['kernel_union_ns'],r['kernel_summed_ns'],r['gpu_uncovered_wall_ns']),(8,10,2))
        case={'begin':{'monotonic_ns':10},'end':{'monotonic_ns':20}}
        record=summaries('[ds4-spec-summary] start_pos=64 steps=3 ok=0 cancellation=unknown begin_monotonic_ns=11 end_monotonic_ns=19')[0]
        self.assertEqual(match_summary(case,{'actual_prompt_tokens':64},[record])['ok'],0)
        self.assertIsNone(match_summary(case,{'actual_prompt_tokens':64},[record,record]))
        self.assertIsNone(match_summary(case,{'actual_prompt_tokens':65},[record]))

    def test_kernel_only_files_and_explicit_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'profile').mkdir()
            (p/'profile/server_kernel_trace.csv').write_text('Start_Timestamp,End_Timestamp,Thread_Id,Correlation_Id,Kernel_Name\n11,19,1,1,gemm\n')
            (p/'gdb.log').write_text('')
            result={'profile_mode':'kernels','cases':[{'name':'cold','begin':{'monotonic_ns':10},'end':{'monotonic_ns':20}}], 'requests':[{'actual_prompt_tokens':64,'request_messages':['secret huge payload']}]}
            (p/'results.json').write_text(json.dumps(result))
            r=analyze(p)
            self.assertEqual(r['clock_status'],'explicit_unverified')
            self.assertEqual(r['cases'][0]['round_count_status'],'unknown_missing_or_ambiguous_summary')
            self.assertNotIn('request_messages',json.dumps(r))
            self.assertEqual(len(list((p/'profile').iterdir())),1)
            result['profile_mode']='system'; (p/'results.json').write_text(json.dumps(result))
            with self.assertRaises(ValueError): analyze(p)

if __name__=='__main__': unittest.main()
