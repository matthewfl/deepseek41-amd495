import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import subprocess
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from qualify_speculation import headline_eligible,qualification_target_met,decode_draft_stream
from test_draft_capture_stream import claim,complete,wait_for

class DecodeDraftQualificationTest(unittest.TestCase):
    def test_diagnostic_never_meets_headline_even_with_passing_rates(self):
        args=SimpleNamespace(perf_cpu=None,profile_sdk=None,freeze_experts=False,
            minimum_probability_ratio=1.0,acceptance_audit=False,capture_decode_drafts=None)
        self.assertTrue(headline_eligible(args))
        self.assertTrue(qualification_target_met(args,True,True))
        args.capture_decode_drafts=Path('/diagnostic')
        self.assertFalse(headline_eligible(args))
        self.assertFalse(qualification_target_met(args,True,True))

    def test_capture_modes_are_mutually_exclusive_before_launch(self):
        tool=Path(__file__).resolve().parents[1]/'tools/qualify_speculation.py'
        result=subprocess.run([sys.executable,str(tool),'--capture-draft','/unused/one',
            '--capture-decode-drafts','/unused/two'],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('not allowed with argument',result.stderr)

    def test_separate_phases_reuse_live_directory_preserve_real_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            provenance={'target_model':'target.gguf','checkpoint':'official/source',
                        'draft_model':'native-mtp.gguf'}
            for phase in ('cold','continued'):
                with decode_draft_stream(root,phase,provenance) as stream:
                    arm=claim(stream.directory)
                    self.assertEqual(arm['request_phase'],phase)
                    self.assertEqual(arm['request_label'],phase+'64k')
                    self.assertEqual(arm['target_model'],'target.gguf')
                    self.assertFalse(arm['headline_eligible'])
                    complete(stream.directory,arm)
                    wait_for(lambda:len(stream.snapshot()['cases'])==1)
                data=json.loads(stream.manifest_path.read_text())
                self.assertEqual(len(data['cases']),1)
                self.assertNotIn('target_top1',data['cases'][0]) # Never fabricate gold IDs.
                metadata=json.loads(Path(data['cases'][0]['metadata']).read_text())
                self.assertEqual(metadata['provenance']['request_phase'],phase)
                self.assertEqual(metadata['provenance']['target_model'],provenance['target_model'])
            self.assertNotEqual(root/'cold/manifest.json',root/'continued/manifest.json')
            self.assertFalse((root/'live/arm').exists())

if __name__=='__main__':unittest.main()
