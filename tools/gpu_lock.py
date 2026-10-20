"""Shared launch/test exclusion; no dependency on a lab checkout."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def exclusive_gpu(*, inherit=False, path=None):
    lock = Path(path or os.environ.get("DS41_GPU_LOCK", ROOT / "build/gpu-tests.lock"))
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BlockingIOError(f"another GPU job holds {lock}") from exc
        # Preserve the original manual launcher's lock across exec of the server.
        os.set_inheritable(stream.fileno(), inherit)
        yield stream
