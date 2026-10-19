"""Default debugger, child status and native backtrace, using CPU Python only."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


@unittest.skipUnless(shutil.which("gdb"), "GDB required for default native launcher")
class NativeLauncherTests(unittest.TestCase):
    def run_python(self, code, debugger=None):
        env = dict(os.environ, DS41_TORCH_PYTHON=sys.executable)
        env.pop("DS41_DEBUGGER", None)
        if debugger is not None:
            env["DS41_DEBUGGER"] = debugger
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(
            [str(root / "scripts/native-python.sh"), "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_default_debugger_and_exit_code(self):
        result = self.run_python(
            "import os;print('GDB='+os.environ['DS41_GDB_ATTACHED']);raise SystemExit(7)"
        )
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn("GDB=1", result.stdout)

    def test_native_crash_records_stack(self):
        result = self.run_python("import os,signal;os.kill(os.getpid(),signal.SIGSEGV)")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SIGSEGV", result.stdout)
        self.assertIn("#0", result.stdout)

    def test_explicit_opt_out_and_invalid_selection(self):
        result = self.run_python(
            "import os;print('GDB='+os.environ['DS41_GDB_ATTACHED'])", "none"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "GDB=0")
        result = self.run_python("raise SystemExit(0)", "invalid")
        self.assertEqual(result.returncode, 2)
        self.assertIn("DS41_DEBUGGER must be", result.stderr)


if __name__ == "__main__":
    unittest.main()
