#!/usr/bin/env python3
"""Small CPU-only actual perf attachment under GDB; no server or GPU."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from perf_cpu_profile import CpuPerfRecorder
from qualify_vocab import native_child

with tempfile.TemporaryDirectory(prefix='ds41-perf-cpu-') as directory:
    out = Path(directory)
    child = None
    profiler = None
    with (out/'gdb.log').open('w') as log:
        debugger = subprocess.Popen(['gdb','--batch','--return-child-result',
            '-ex','set pagination off','-ex','handle SIGTERM nostop noprint pass',
            '-ex','run','--args',sys.executable,'-c',
            'import math\nx=0.1\nwhile True: x=math.sin(x)+0.1'],
            stdout=log,stderr=subprocess.STDOUT)
        try:
            until = time.monotonic()+10
            while time.monotonic()<until:
                child = native_child(debugger.pid,Path(sys.executable).resolve())
                if child: break
                if debugger.poll() is not None: raise RuntimeError((out/'gdb.log').read_text())
                time.sleep(.02)
            assert child
            profiler = CpuPerfRecorder(child,out)
            profiler.start()
            time.sleep(.6)
            status = profiler.stop()
            assert status['clean_flush'],status
            assert profiler.process.poll() is not None
            # Profile has actual decoded user-mode samples, not merely a header.
            report=subprocess.run(['perf','script','-i',str(out/'cpu.perf.data')],capture_output=True,text=True,check=True)
            assert 'cpu-clock:u' in report.stdout
            print(json.dumps({'passed':True,'perf':status,'samples':report.stdout.count('cpu-clock:u')}))
        finally:
            if profiler is not None: profiler.stop()
            if child:
                try: os.kill(child,signal.SIGTERM)
                except ProcessLookupError: pass
            try: debugger.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if child:
                    try: os.kill(child,signal.SIGKILL)
                    except ProcessLookupError: pass
                debugger.kill();debugger.wait(timeout=5)
