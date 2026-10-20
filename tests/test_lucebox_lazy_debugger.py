"""CPU-only fake-server tests for lazy GDB symbols and abnormal-stop stacks."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

@unittest.skipUnless(shutil.which('gdb') and shutil.which('cc'), 'GDB and C compiler required')
class LazyDebuggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.lab=Path(cls.temp.name)
        (cls.lab/'run').mkdir();(cls.lab/'model.gguf').touch()
        source=cls.lab/'fake.c';cls.engine=cls.lab/'fake-server'
        source.write_text('#include <stdlib.h>\n#include <stdio.h>\nvoid crash_here(void){*(volatile int*)0=1;}\nint main(void){if(getenv("FAKE_CRASH"))crash_here();puts("FAKE_NORMAL");return 7;}\n')
        subprocess.run(['cc','-g','-O0',str(source),'-o',str(cls.engine)],check=True)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def launch(self,crash=False):
        env=os.environ.copy();env.update(DS41_LAB_ROOT=str(self.lab),DS41_MODEL=str(self.lab/'model.gguf'),DS41_PROFILE='bootstrap-mixed',DS41_ENGINE_BINARY=str(self.engine),DS41_DEBUGGER='gdb')
        env.pop('FAKE_CRASH',None)
        if crash:env['FAKE_CRASH']='1'
        script=Path(__file__).resolve().parents[1]/'scripts/start-lucebox-decode.sh'
        return subprocess.run([str(script)],env=env,text=True,capture_output=True,timeout=20)
    def test_normal_exit_preserves_child_status_without_loading_symbols(self):
        r=self.launch();self.assertEqual(r.returncode,7,r.stdout+r.stderr)
        self.assertIn('FAKE_NORMAL',r.stdout);self.assertNotIn('loading shared-library symbols',r.stdout)
    def test_crash_loads_symbols_and_records_native_stack(self):
        r=self.launch(True);self.assertNotEqual(r.returncode,0)
        self.assertIn('loading shared-library symbols after abnormal stop',r.stdout)
        self.assertIn('SIGSEGV',r.stdout);self.assertIn('#0',r.stdout);self.assertIn('crash_here',r.stdout)
if __name__=='__main__':unittest.main()
