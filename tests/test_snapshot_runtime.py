"""Exercise real ELF dependency relocation, without GPU or model loading."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from snapshot_runtime import snapshot


class RuntimeSnapshotTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc') and shutil.which('ldd'), 'ELF toolchain required')
    def test_runs_after_original_library_is_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / 'project'
            project.mkdir()
            library = project / 'libexample.so'
            source = project / 'example.c'
            source.write_text('int answer(void) { return 42; }\n')
            subprocess.run(['cc', '-shared', '-fPIC', str(source), '-o', str(library)], check=True)
            main = project / 'main.c'
            main.write_text('int answer(void); int main(void) { return answer() == 42 ? 0 : 1; }\n')
            binary = project / 'example'
            subprocess.run(['cc', str(main), '-L' + str(project), '-lexample',
                            '-Wl,-rpath,' + str(project), '-o', str(binary)], check=True)
            receipt = snapshot(binary, project, root / 'snapshot')
            self.assertTrue(receipt['verified'])
            self.assertIn('libexample.so', receipt['libraries'])
            self.assertEqual(len(receipt['libraries']['libexample.so']['sha256']), 64)
            library.unlink()
            environment = dict(os.environ, LD_LIBRARY_PATH=receipt['LD_LIBRARY_PATH'])
            subprocess.run([receipt['executable']], env=environment, check=True)


if __name__ == '__main__':
    unittest.main()
