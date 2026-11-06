import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bench'))
from analyze_cohort_prepare_timing import analyze

class PrepareTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=(ROOT/'docs/evidence/cohort-prepare-timing/qualification-v1/candidate-on.log').read_text()
        cls.raw=source
        # Keep the actual complete cohort plus its empty reset, not cancelled work.
        cls.completed='\n'.join(line for line in source.splitlines()if line.startswith(('[ds41-cohort-wall]','[ds41-cohort-prepare]'))and 'status=partial_cancelled'not in line)
    def test_real_complete_record_partitions_without_nested_doublecount(self):
        result=analyze(self.completed,8.112495798995951)
        self.assertAlmostEqual(sum(r['seconds']for r in result['partition']),result['prepare_s'])
        self.assertAlmostEqual(sum(r['prepare_fraction']for r in result['partition']),1)
        self.assertTrue(result['nested_diagnostics_not_additive'])
        self.assertGreater(next(r['seconds']for r in result['partition']if r['phase'].startswith('Attention graph execution')),0)
    def test_nonempty_cancelled_work_requires_explicit_partial_analysis(self):
        with self.assertRaises(AssertionError):analyze(self.raw,8.112495798995951)
        analyze(self.raw,8.112495798995951,allow_nonempty_partial=True)
    def test_missing_group_cannot_silently_look_like_zero_work(self):
        lines=self.completed.splitlines();lines.pop(next(i for i,l in enumerate(lines)if 'kind=kv_only'in l))
        with self.assertRaises(AssertionError):analyze('\n'.join(lines),8.112495798995951)
    def test_corrupt_call_count_rejected(self):
        with self.assertRaises(AssertionError):analyze(self.completed.replace('kind=normal calls=24','kind=normal calls=25'),8.112495798995951)
    def test_invalid_engine_accounting_rejected(self):
        with self.assertRaises(AssertionError):analyze(self.completed.replace('engine_accounting_valid=1','engine_accounting_valid=0',1),8.112495798995951)
if __name__=='__main__':unittest.main()
