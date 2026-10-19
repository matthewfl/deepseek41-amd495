"""Real canonical expert: dedup, bounded jobs, cancellation, restart reuse."""

import argparse
from concurrent.futures import CancelledError
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import threading
import time
from ds41_checkpoint import NativeCheckpoint
from ds41_quantization_service import QuantizationService, QuantizationBusy

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
checkpoint = NativeCheckpoint(a.catalog)
service = None


def drain(service):
    deadline = time.monotonic() + 10
    while service.stats()["pending"]:
        assert time.monotonic() < deadline, "jobs did not retire"
        time.sleep(0.005)


try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        service = QuantizationService(checkpoint, root, max_jobs=1)
        entered, proceed = threading.Event(), threading.Event()
        original = service.quantizer.quantize

        def blocked(*args, **kwargs):
            entered.set()
            assert proceed.wait(10), "test gate timeout"
            return original(*args, **kwargs)

        service.quantizer.quantize = blocked
        first = service.request(("main", 0, 0))
        assert entered.wait(10)
        duplicate = service.request(("main", 0, 0))
        first.cancel()
        try:
            service.request(("main", 0, 1))
        except QuantizationBusy:
            pass
        else:
            raise AssertionError("job limit did not reject")
        proceed.set()
        result = duplicate.result(30)
        try:
            first.result()
        except CancelledError:
            pass
        else:
            raise AssertionError("client cancellation ignored")
        drain(service)
        assert not result.reused
        assert (
            result.key.source_sha256
            == "91b10d6e5e20370529ef60e4a8d9dcd0dd23151e53b1aa1b11804970943ffe7a"
        )
        artifact = service.store.get(result.key)
        assert sum(map(len, artifact.payloads.values())) == 11059200
        initial_stats = service.stats()
        service.close()
        assert service.stats()["closed"] and service.stats()["source_cache"] is None
        service = QuantizationService(checkpoint, root, max_jobs=1)
        reused = service.request(("main", 0, 0)).result(30)
        drain(service)
        assert reused.reused and reused.record_id == result.record_id
        # Pressure pause cancels work at a projection boundary without making
        # a partially prepared expert visible.
        entered.clear()
        proceed.clear()
        original = service.quantizer.quantize
        service.quantizer.quantize = blocked
        cancelled = service.request(("main", 0, 1))
        assert entered.wait(10)
        service.pause()
        try:
            service.request(("main", 0, 2))
        except QuantizationBusy:
            pass
        else:
            raise AssertionError("paused service admitted work")
        proceed.set()
        try:
            cancelled.result(30)
        except CancelledError:
            pass
        else:
            raise AssertionError("paused job did not cancel")
        drain(service)
        assert len(list(service.store.refs.iterdir())) == 1
        service.resume()
        final_stats = service.stats()
        assert final_stats["reserved_bytes"] == 0
        service.close()
        service = None
        print(
            json.dumps(
                dict(
                    status="PASS",
                    generated=asdict(result),
                    restart=asdict(reused),
                    initial_stats=initial_stats,
                    final_stats=final_stats,
                    deduplicated_client_cancel_did_not_abort_shared_job=True,
                    pause_cancel_prevented_partial_publication=True,
                    scope="Real CPU server-owned FP2S preparation and restart persistence; no GPU-tier publication, calibration quality acceptance, MTP or TPS claim",
                ),
                indent=2,
            )
        )
finally:
    if service is not None:
        service.close()
    checkpoint.close()
