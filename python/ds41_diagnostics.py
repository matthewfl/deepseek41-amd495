"""Opt-in bounded Python owner-stack sampling; no tensor inspection or GPU work."""

import json
import math
import sys
import threading
import time
import traceback


class OwnerStackSampler:
    def __init__(self, owner, *, interval, output=None):
        if not math.isfinite(interval) or not 1 <= interval <= 600:
            raise ValueError("stack sample interval must be 1..600 seconds")
        self.owner = owner
        self.interval = interval
        self.output = sys.stderr if output is None else output
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="ds41-stack-sampler", daemon=True
        )
        self.thread.start()

    def sample(self):
        frame = sys._current_frames().get(self.owner.ident)
        if frame is None:
            return None
        try:
            frames = traceback.extract_stack(frame, limit=32)
            # No locals, source lines or tensor contents are emitted.
            return dict(
                diagnostic="model_owner_stack",
                monotonic=time.monotonic(),
                thread=self.owner.name,
                frames=[
                    dict(file=f.filename, line=f.lineno, function=f.name)
                    for f in frames
                ],
            )
        finally:
            del frame

    def _run(self):
        while not self.stop.wait(self.interval):
            if not self.owner.is_alive():
                return
            record = self.sample()
            if record is not None:
                print(json.dumps(record), file=self.output, flush=True)

    def close(self):
        self.stop.set()
        self.thread.join(2)
