import csv
import json
import sqlite3
import random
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
            (d/'progress.json').write_text(json.dumps({'cases':[{'name':'warm','begin':{'monotonic_ns':10,'monotonic_raw_ns':1000},'end':{'monotonic_ns':80,'monotonic_raw_ns':1070}}]}))
            report=p.analyze(d)
            self.assertEqual(report['cases']['warm']['kernel_families']['unknown']['count'],2)
            result=report['cases']['all']
            self.assertEqual(result['kernel_families']['unknown']['count'],3)
            self.assertEqual(result['kernel_families']['unknown']['rule_counts'],{'no source-name rule matched':3})
            self.assertEqual(result['kernel_stats'][0]['summed_ns'],49)
            self.assertEqual(result['kernel_stats'][0]['union_wall_ns'],39)
            self.assertEqual(result['kernel_stats'][0]['duration_quantiles_ns']['p50'],20)
            self.assertEqual(result['gpu']['summed_ns'],49)
            self.assertEqual(result['gpu']['union_wall_ns'],39)
            self.assertEqual(result['join_counts'],{'joined':1,'ambiguous_api_correlation':1,'missing_api':1})
            self.assertEqual(result['categories']['ggml.MUL_MAT']['count'],1)
            self.assertEqual(result['cpu']['marker']['union_wall_ns'],39)
            self.assertEqual(next(r['dispatch_metadata']['src0'] for r in result['top_kernel_op_shapes'] if 'src0' in r['dispatch_metadata']),'q8_0[4,4]')

    def test_actual_late_chunk_and_speculative_phase_windows(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            header=['Start_Timestamp','End_Timestamp','Thread_Id','Correlation_Id','Function']
            records={
                'kernel':[(25,35,'1','1','hc_expand')],
                'hip_api':[(22,23,'1','1','hipLaunchKernel')],
                'marker_api':[(20,30,'1','2','ds4.layer_range mode=dense tokens=1023 layer_begin=0 layer_end=1 device=0'),
                              (31,40,'1','3','ds4.layer_range mode=dense tokens=895 layer_begin=1 layer_end=40 device=0'),
                              (41,49,'1','4','ds4.paged_gathered_step mode=batched tokens=1'),
                              (50,60,'1','5','ds4.spec_decode.round mode=batched tokens=31'),
                              (61,70,'1','6','ds4.spec_decode.round mode=batched tokens=31'),
                              (71,80,'1','7','ds4.quant.publish bytes=10 work_id=1'),
                              (81,90,'1','8','ds4.quant.publish bytes=20 work_id=2')]}
            for kind,values in records.items():
                with (d/f'server_{kind}_trace.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(header[:-1]+(['Kernel_Name'] if kind=='kernel' else ['Function']));w.writerows(values)
            (d/'progress.json').write_text(json.dumps({'cases':[{'name':'cold64k','begin':{'monotonic_ns':10,'monotonic_raw_ns':1000},'end':{'monotonic_ns':95,'monotonic_raw_ns':1085}}]}))
            (d/'cold64k.json').write_text(json.dumps({'actual_prompt_tokens':65536,'prefill_s':.04}))
            logs=[]
            result=p.analyze(d,clock='monotonic_ns',log=logs.append)
            phases={x['name']:x for x in result['phase_windows']}
            late=phases['cold64k_late_prefill_64512_to65536_envelope']
            self.assertEqual((late['cpu_begin_ns'],late['cpu_end_ns']),(20,50))
            self.assertEqual(phases['cold64k_decode_rounds_envelope']['round_count'],2)
            self.assertEqual(result['cases']['cold64k']['cpu']['marker']['operations']['ds4.quant.publish']['count'],2)
            self.assertEqual(result['cases']['cold64k']['cpu']['marker_classes']['background']['count'],2)
            self.assertIn('analysis complete',logs)

    def test_spatial_candidates_match_exact_nested_interval_search(self):
        db=sqlite3.connect(':memory:')
        db.execute('CREATE TABLE marker(a INTEGER,b INTEGER,tid TEXT,cid TEXT,name TEXT)')
        origin=900_000_000_000_001
        scopes=[(origin,origin+20_000_000,'1','0','ggml.dispatch outer'),
                (origin+10_000_000,origin+11_000_000,'1','1','ggml.dispatch inner'),
                (origin+1,origin+999_999,'2','2','ggml.dispatch other_thread')]
        rng=random.Random(17)
        for i in range(100):
            a=origin+rng.randrange(25_000_000)
            scopes.append((a,a+rng.randrange(1,2_000_000),str(i%3),str(i+3),f'ggml.dispatch random{i}'))
        db.executemany('INSERT INTO marker VALUES(?,?,?,?,?)',scopes)
        coordinates=p.index_dispatch(db)
        examples=[(origin+11_000_001,origin+12_000_000,'1'), # later inner fails; outer contains
                  (origin+10_000_001,origin+10_999_999,'1'),
                  (origin-1,origin,'1'),(origin+999_999,origin+1_000_001,'2'),
                  (origin+50_000_000,origin+50_000_001,'1')]
        for _ in range(200):
            a=origin+rng.randrange(-100,30_000_000)
            examples.append((a,a+rng.randrange(0,2_000_000),str(rng.randrange(3))))
        for a,b,tid in examples:
            expected=db.execute('SELECT name FROM marker WHERE tid=? AND a<=? AND b>=? ORDER BY b-a,a DESC LIMIT 1',(tid,a,b)).fetchone()
            self.assertEqual(p.innermost_dispatch(db,(a,b,tid),coordinates),expected)
        db.close()

    def test_family_rules_precedence_and_unknown_are_explicit(self):
        examples = {
            'void ds41_iq1::route_gemv<float>()': 'moe_ffn',
            'mul_mat_vec_moe_q8': 'moe_ffn',
            'expert_gemm': 'moe_ffn',
            'flash_attn_ext_f16': 'attention',
            'ds4_indexed_attn': 'attention',
            'void hc_boundary_kernel()': 'hc',
            'hc_expand_f32': 'hc',
            'void (anonymous namespace)::mmb_routed_glu_kernel<64, 64, 16, 32, 48, true>()': 'moe_ffn',
            'void mmb_iq2_selector_routed_glu_kernel<128,128,32,64,48,true>()': 'moe_ffn',
            'void mmb_routed_kernel<128,64,32,32,42,false>()': 'moe_ffn',
            'void ds41_bulk_native_gate_up<64,16,32>()': 'moe_ffn',
            'void ds41_bulk_native_project<2,64,16,32>()': 'moe_ffn',
            'ds41_bulk_native_hidden': 'unknown',
            'ds4_prefill_two_pass::qk_tiled(float*)': 'attention',
            'ds4_prefill_two_pass::pv_tiled(float*)': 'attention',
            'ds4_prefill_two_pass::softmax(__half*)': 'attention',
            'hipblas_gemm': 'other_linear',
            'mul_mat_q8': 'other_linear',
            '__amd_rocclr_copyBuffer': 'copy_fill',
            '__amd_rocclr_fillBufferAligned': 'copy_fill',
            'dequantize_q8': 'quantization',
            'quantize_q8': 'quantization',
            'softmax_f32': 'routing_indexing',
            'router_topk': 'routing_indexing',
            'ds4_indexer_score': 'routing_indexing',
            'rms_norm_f32': 'elementwise',
            'unrecognized': 'unknown',
        }
        for name, expected in examples.items():
            with self.subTest(name=name):
                family,rule=p.kernel_family(name)
                self.assertEqual(family,expected)
                self.assertTrue(rule)
        self.assertEqual(p.category('softmax_f32','ggml.dispatch op=FLASH_ATTN_EXT'),'ggml.FLASH_ATTN_EXT')
        self.assertEqual(p.kernel_family('softmax_f32')[0],'routing_indexing')

    def test_csv_rejects_duplicate_header_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'a.csv'
            f.write_text('Start_Timestamp,End_Timestamp,Thread_Id,Correlation_Id,Thread_Id\n1,2,3,4,5\n')
            with self.assertRaises(ValueError):list(p.rows(f))
            f.write_text('Start_Timestamp,End_Timestamp,Thread_Id,Correlation_Id\n1,2,3,4,5\n')
            with self.assertRaises(ValueError):list(p.rows(f))


if __name__=='__main__':unittest.main()
