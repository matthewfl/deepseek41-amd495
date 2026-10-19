"""External process deadline that can signal a parent blocked inside native code.

Linux pidfds bind signals to the original process and notice normal exit. The
watchdog never imports Torch or touches the GPU. Normal cleanup cancels it.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

_WORKER = r"""
import json,os,pathlib,select,signal,sys,time
pid=int(sys.argv[1]);seconds=float(sys.argv[2]);grace=float(sys.argv[3]);event=sys.argv[4]
if os.getppid()!=pid:sys.exit(0)
fd=os.pidfd_open(pid)
try:
    if select.select([fd],[],[],seconds)[0]:sys.exit(0)
    if event:
        try:
            pathlib.Path(event).write_text(json.dumps(dict(status="hard_inference_deadline",seconds=seconds,
                signal="SIGTERM",observed_unix_time=time.time()))+"\n")
        except OSError:pass
    try:signal.pidfd_send_signal(fd,signal.SIGTERM)
    except ProcessLookupError:sys.exit(0)
    if not select.select([fd],[],[],grace)[0]:
        try:signal.pidfd_send_signal(fd,signal.SIGKILL)
        except ProcessLookupError:pass
finally:os.close(fd)
"""


class InferenceDeadline:
    def __init__(self, seconds=600, *, grace=10, event_path=None):
        if not 0 < seconds <= 3600 or not 0 <= grace <= 60:
            raise ValueError("invalid inference deadline")
        self.seconds, self.grace = seconds, grace
        self.event_path = "" if event_path is None else str(Path(event_path).resolve())
        self.process = None

    def arm(self):
        self.cancel()
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _WORKER,
                str(os.getpid()),
                str(self.seconds),
                str(self.grace),
                self.event_path,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )

    def cancel(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def __enter__(self):
        self.arm()
        return self

    def __exit__(self, *args):
        self.cancel()
