import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('adapter',Path(__file__).resolve().parents[1]/'tools/diagnostics/prepare_mtp_phase_screen.py')
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)

class PhaseLabels(unittest.TestCase):
    def test_conditional_labels_and_final_censor(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);checkpoint=root/'checkpoint';checkpoint.mkdir()
            (checkpoint/'config.json').write_text(json.dumps({'text_config':{'dspark_noise_token_id':99}}))
            trace=[]
            for phase,start in [('cold',100),('continued',200)]:
                entries=[];heads=[]
                for index,pos in enumerate([start,start+3]):
                    capture=root/'drafts'/phase/str(index);capture.mkdir(parents=True)
                    meta=dict(block_size=2,seed_token=7,provenance=dict(checkpoint=str(checkpoint)))
                    (capture/'metadata.json').write_text(json.dumps(meta))
                    (capture/'noise_ids.i32').write_bytes(struct.pack('<ii',7,99))
                    entries.append(dict(name=str(index),capture=str(capture),position=pos,capture_case_id=f'{phase}:{index}'))
                    heads.append(dict(case=str(index),position=pos,ids=[7,11,12]))
                (root/'drafts'/phase/'manifest.json').write_text(json.dumps(dict(cases=entries)))
                (root/f'{phase}-head-replay.jsonl').write_text('\n'.join(map(json.dumps,heads)))
                trace += ['[ds4-spec-token] out=0 step=0 slot=1 token=11',
                          '[ds4-spec-token] out=1 step=0 slot=2 token=12',
                          '[ds4-spec-token] out=2 step=0 slot=3 token=13 bonus',
                          '[ds4-spec-token] out=3 step=1 slot=1 token=14',
                          f'[ds4-spec-summary] start_pos={start} generated=4 steps=2']
            (root/'gdb.log').write_text('\n'.join(trace))
            cases=adapter.prepare(root)['cases'];self.assertEqual(len(cases),4)
            self.assertEqual(cases[0]['target_known'],[11,12,13]);self.assertFalse(cases[0]['labels_censored'])
            self.assertEqual(cases[1]['target_known'],[14]);self.assertTrue(cases[1]['labels_censored'])
            # Missing bonus means the observed prefix is not a complete ordinary round.
            (root/'gdb.log').write_text('\n'.join(trace).replace('token=13 bonus','token=13'))
            with self.assertRaises(AssertionError):adapter.prepare(root)

if __name__=='__main__':unittest.main()
