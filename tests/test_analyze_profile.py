import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import analyze_profile as p


class ProfileTests(unittest.TestCase):
    def test_union_nested_and_overlapping(self):
        self.assertEqual(p.union_ns([(1,10),(2,3),(8,15),(20,22)]),16)

    def test_clock_exclusion_and_ambiguity(self):
        cases=[{'begin':{'monotonic_ns':10,'monotonic_raw_ns':110},'end':{'monotonic_ns':20,'monotonic_raw_ns':120}}]
        self.assertEqual(p.choose_clock(cases,(100,130))['selected'],'monotonic_raw_ns')
        self.assertIsNone(p.choose_clock(cases,(0,130))['selected'])

    def test_sdk_bracketing_selects_measured_clock(self):
        samples=[{'status':0,'sdk_timestamp':15,'before':{'monotonic':10,'raw':100},'after':{'monotonic':20,'raw':110}}]
        self.assertEqual(p.probe_clock(samples),'monotonic_ns')
        samples[0]['status']=1
        self.assertIsNone(p.probe_clock(samples))

    def test_join_uses_cpu_dispatch_thread_and_preserves_shapes(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            def write(kind, records, kernel=False):
                with (d/f'server_{kind}_trace.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['Start_Timestamp','End_Timestamp','Thread_Id','Correlation_Id','Kernel_Name' if kernel else 'Function']);w.writerows(records)
            write('kernel',[(50,70,'99','7','mystery'),(60,80,'99','8','mystery'),(81,90,'99','9','mystery')],True)
            write('hip_api',[(15,16,'1','7','hipLaunchKernel'),(20,21,'1','8','hipLaunchKernel'),(22,23,'1','8','duplicate')])
            label='ggml.dispatch id=1 op=MUL_MAT out=f32[4,1] fusion=start src0=q8_0[4,4]'
            write('marker_api',[(1,40,'1','100','ggml.dispatch op=ADD'),(10,30,'1','101',label),(11,29,'2','102','ggml.dispatch op=WRONG')])
            result=p.analyze(d)['cases']['all']
            self.assertEqual(result['gpu']['summed_ns'],49)
            self.assertEqual(result['gpu']['union_wall_ns'],39)
            self.assertEqual(result['join_counts'],{'joined':1,'ambiguous_api_correlation':1,'missing_api':1})
            self.assertEqual(result['categories']['ggml.MUL_MAT']['count'],1)
            self.assertEqual(result['cpu']['marker']['union_wall_ns'],39)
            self.assertEqual(next(r['dispatch_metadata']['src0'] for r in result['top_kernel_op_shapes'] if 'src0' in r['dispatch_metadata']),'q8_0[4,4]')

    def test_csv_rejects_duplicate_header_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'a.csv'
            f.write_text('Start_Timestamp,End_Timestamp,Thread_Id,Correlation_Id,Thread_Id\n1,2,3,4,5\n')
            with self.assertRaises(ValueError):list(p.rows(f))
            f.write_text('Start_Timestamp,End_Timestamp,Thread_Id,Correlation_Id\n1,2,3,4,5\n')
            with self.assertRaises(ValueError):list(p.rows(f))


if __name__=='__main__':unittest.main()
