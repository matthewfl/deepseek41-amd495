"""Check full-vocabulary KL and strict prefix/checksum rejection in quality CLI."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('sequence_quality', Path(__file__).resolve().parents[1]/'tools/evaluate_native_sequences.py')
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)

class SequenceQualityTests(unittest.TestCase):
    def fixture(self, root):
        teacher=root/'teacher'; teacher.mkdir()
        ref=teacher/'teacher-0.bin'; np.log(np.array([.75,.25],dtype='<f4')).tofile(ref)
        tokens=teacher/'token-prefixes.txt'; tokens.write_text('1 2\n')
        manifest=dict(status='COMPLETE',token_prefixes_sha256=quality.digest(tokens),positions=[dict(index=0,case='known',step=0,prefix_token_ids=[1,2],vocab_size=2,logits_file=ref.name,logits_sha256=quality.digest(ref))])
        (teacher/'manifest.json').write_text(json.dumps(manifest))
        candidate=root/'candidate-0.bin'; np.log(np.array([.5,.5],dtype='<f4')).tofile(candidate)
        return SimpleNamespace(teacher=teacher,candidate_prefix=str(root/'candidate'),candidate_tokens=tokens,candidate_revision='fixture',output=root/'result.json')

    def test_full_distribution_and_nll(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.fixture(Path(tmp));quality.compare(a);x=json.loads(a.output.read_text())
            expected=.75*np.log(1.5)+.25*np.log(.5)
            self.assertAlmostEqual(x['aggregate']['mean_kl_reference_to_candidate'],expected,places=7)
            self.assertAlmostEqual(x['continuation_score']['candidate_greedy_continuation_nll'],np.log(2),places=7)
            self.assertEqual(x['aggregate']['rows'],1)

    def test_wrong_prefix_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.fixture(Path(tmp));a.candidate_tokens=Path(tmp)/'wrong.txt';a.candidate_tokens.write_text('1 3\n')
            with self.assertRaisesRegex(ValueError,'exact teacher prefixes'):quality.compare(a)

    def test_corrupt_reference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.fixture(Path(tmp));(a.teacher/'teacher-0.bin').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'checksum'):quality.compare(a)

    def test_nonfinite_candidate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.fixture(Path(tmp));np.array([np.nan,0],dtype='<f4').tofile(Path(tmp)/'candidate-0.bin')
            with self.assertRaisesRegex(ValueError,'finite'):quality.compare(a)

if __name__=='__main__':unittest.main()
