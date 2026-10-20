import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from owned_benchmark_status import benchmark_record_terminal


class TerminalRecordTest(unittest.TestCase):
    def test_progress_and_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'record'
            self.assertFalse(benchmark_record_terminal(path))
            for data in (b'', b'{', b'{"status":"RUNNING"}', b'{"status":"LAUNCHING"}',
                         b'{"status":null}', b'[]',
                         b'{"kind":"initial"}\n{"kind":"request"}\n',
                         b'{"kind":"terminal","status":"FAILED"}\n{'):
                path.write_bytes(data)
                self.assertFalse(benchmark_record_terminal(path), data)
            for data in (b'{"status":"PASS_DURABLE_IDLE_BASELINE"}',
                         b'{"status":"FAILED"}',
                         b'{"kind":"initial"}\n{"kind":"terminal","status":"COMPLETED"}\n'):
                path.write_bytes(data)
                self.assertTrue(benchmark_record_terminal(path), data)


if __name__ == '__main__':
    unittest.main()
