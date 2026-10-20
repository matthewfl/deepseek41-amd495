"""Tiny actual mlock + DLPack lifetime check; no model load or TPS claim."""

import gc
import json
import resource
import tempfile
from pathlib import Path
import torch
from ds41_mapped_weights import MappedFileBytes, locked_payload_stats
from ds41_pressure import LinuxMemory

library = Path("build-pressure/libds41_mapped_weights.so").resolve()
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "weights"
    path.write_bytes(bytes(range(256)) * 4096)
    before = LinuxMemory().sample()
    mapped = MappedFileBytes(path, 17, 65536, library=library)
    tensor = mapped.tensor()
    torch.cuda.synchronize()
    live = LinuxMemory().sample()
    stats = locked_payload_stats()
    assert stats["mapped_locked_bytes"] == 69632, stats
    assert live.process_locked >= before.process_locked + 69632
    mapped.close()
    assert locked_payload_stats()["mapped_locked_bytes"] == 69632
    assert bytes(tensor[:256].cpu().tolist()) == path.read_bytes()[17:273]
    del tensor
    gc.collect()
    assert locked_payload_stats()["mapped_locked_bytes"] == 0
    after = LinuxMemory().sample()
    assert after.process_locked == before.process_locked
    # Lock failure is fatal and fully unwinds; there is no pageable fallback.
    old = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    try:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, old[1]))
        try:
            MappedFileBytes(path, 0, 65536, library=library)
        except RuntimeError as error:
            assert "mlock mapped expert failed" in str(error), str(error)
        else:
            raise AssertionError("unlocked fallback accepted")
        assert locked_payload_stats()["mapped_locked_bytes"] == 0
    finally:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, old)
    report = dict(
        status="pass",
        payload_bytes=65536,
        locked_bytes=69632,
        vmlck_before=before.process_locked,
        vmlck_live=live.process_locked,
        vmlck_after=after.process_locked,
        process_swap_bytes=live.process_swap,
        dlpack_retains_lock=True,
        memlock_failure_closed=True,
        scope="single tiny mapped payload, not full-model residency or pressure eviction",
    )
    print(json.dumps(report), flush=True)
