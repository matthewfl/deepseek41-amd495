"""Verify low memlock is rejected before any configure/build/test command."""
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CpuEnvironmentTests(unittest.TestCase):
    def test_low_hard_limit_fails_before_cmake(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            marker = directory / 'cmake-ran'
            fake = directory / 'cmake'
            fake.write_text('#!/bin/sh\ntouch "$DS41_CMAKE_MARKER"\nexit 0\n')
            fake.chmod(0o755)
            env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ['PATH'],
                       DS41_CMAKE_MARKER=str(marker), DS41_BUILD_JOBS='2')

            def low_limit():
                resource.setrlimit(resource.RLIMIT_MEMLOCK, (8 << 20, 8 << 20))

            result = subprocess.run(['bash', str(ROOT / 'scripts/check.sh')],
                                    env=env, text=True, capture_output=True,
                                    preexec_fn=low_limit, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('memlock limit of at least 256 MiB', result.stderr)
            self.assertIn('soft=8388608 bytes, hard=8388608 bytes', result.stderr)
            self.assertIn('CONTRIBUTING.md', result.stderr)
            self.assertFalse(marker.exists(), 'CMake ran before the resource preflight')


if __name__ == '__main__':
    unittest.main()
