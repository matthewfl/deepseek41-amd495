"""Bounded opt-in perf attachment; callers must stop before retiring the target."""
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import time

class CpuPerfRecorder:
    def __init__(self, pid: int, output: Path):
        self.output = output
        self.command = ['perf', 'record', '-e', 'cpu-clock:u', '-F', '99',
                        '--call-graph', 'dwarf,4096', '--clockid', 'mono',
                        '-p', str(pid), '-o', str(output/'cpu.perf.data')]
        self.process = None
        self.log = None
        self.status = {'enabled': True, 'native_pid': pid, 'command': self.command,
                       'started_utc': None, 'exit': None, 'forced_kill': False, 'interrupt_requested': False}

    def start(self):
        self.log = (self.output/'cpu.perf.log').open('w')
        self.process = subprocess.Popen(self.command, stdout=self.log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        self.status['started_utc'] = datetime.now(timezone.utc).isoformat()
        # Fail before issuing measured work if permissions/event setup are denied.
        time.sleep(.2)
        if self.process.poll() is not None:
            raise RuntimeError('CPU perf attachment exited early; inspect cpu.perf.log')

    def stop(self):
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    try:
                        os.killpg(self.process.pid, signal.SIGINT)
                        self.status['interrupt_requested'] = True
                    except ProcessLookupError:
                        pass
                try:
                    self.status['exit'] = self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.status['forced_kill'] = True
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.status['exit'] = self.process.wait(timeout=5)
        finally:
            if self.log is not None:
                self.log.close()
            self.status['finished_utc'] = datetime.now(timezone.utc).isoformat()
            data = self.output/'cpu.perf.data'
            self.status['data_bytes'] = data.stat().st_size if data.exists() else 0
        # perf versions may re-raise the requested SIGINT after writing the data.
        expected_exit = self.status['exit'] == 0 or (self.status['interrupt_requested'] and
                         self.status['exit'] in (-signal.SIGINT, 128+signal.SIGINT))
        self.status['data_readable'] = False
        if self.status['data_bytes'] and expected_exit and not self.status['forced_kill']:
            checked = subprocess.run(['perf', 'report', '--header-only', '--stdio', '-i', str(data)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            self.status['data_readable'] = checked.returncode == 0
        self.status['clean_flush'] = expected_exit and not self.status['forced_kill'] and self.status['data_readable']
        return self.status
