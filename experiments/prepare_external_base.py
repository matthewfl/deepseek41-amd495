"""Import release expert identities; no model inference or weight duplication.

This preparation reads canonical/compact payloads to establish provenance.
It does not certify quantization quality or preload the158GiB expert base.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time
import torch
from ds41_artifacts import canonical, digest
from ds41_checkpoint import NativeCheckpoint
from ds41_compact_gguf import MODEL
from ds41_external_base import ExternalCompactStore, RELEASE_CODEC
from ds41_gpu_experts import GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", default="cache/official-1017.sqlite")
p.add_argument("--release", type=Path, default=MODEL)
p.add_argument("--store", type=Path, default=Path("cache/external-base"))
p.add_argument("--layers", type=int, default=40)
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
if not 1 <= a.layers <= 40 or not 1 <= a.workers <= 32:
    p.error("bounded layer/worker counts required")
torch.set_num_threads(32)
checkpoint = NativeCheckpoint(a.catalog)
store = ExternalCompactStore(
    a.store, release=a.release, source_identity=checkpoint.metadata["source_identity"]
)
pool = GpuExpertPool(
    checkpoint, gpu_budget=0, cpu_budget=512 << 20, workers=a.workers, prefetch_limit=8
)
started = time.monotonic()
records = []
report = dict(
    status="preparing",
    source_identity=checkpoint.metadata["source_identity"],
    release_codec=RELEASE_CODEC,
    release=str(a.release.resolve()),
    release_fingerprint=list(store.header.fingerprint),
    quality_approved=False,
    layers=a.layers,
    scope="provenance preparation only; not inference, quality approval or full-base residency",
)
output = Path("records/external-base-preparation.json")


def save(status):
    report.update(
        status=status,
        prepared_experts=len(records),
        elapsed_seconds=time.monotonic() - started,
    )
    # Each file replacement is atomic; readers cannot see a partial JSON write.
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)


try:
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        for layer in range(a.layers):
            for first in range(0, 384, 16):
                keys = [("main", layer, e) for e in range(first, min(first + 16, 384))]
                pending = [
                    executor.submit(pool.canonical_source_hash, key) for key in keys
                ]
                for key, future in zip(keys, pending):
                    version = store.register(key, future.result())
                    records.append(
                        dict(
                            key=list(key),
                            artifact=asdict(version.artifact),
                            record_id=version.record_id,
                        )
                    )
            save("preparing")
            print(
                json.dumps(
                    dict(
                        layer=layer,
                        experts=len(records),
                        elapsed_seconds=report["elapsed_seconds"],
                    )
                ),
                flush=True,
            )
    body = canonical(
        dict(
            source_identity=report["source_identity"],
            release=report["release"],
            release_fingerprint=report["release_fingerprint"],
            release_codec=RELEASE_CODEC,
            quality_approved=False,
        )
    )
    envelope = canonical(dict(sha256=digest(body), manifest=json.loads(body)))
    store._atomic(a.store / "manifest.json", envelope, immutable=False)
    report.update(
        manifest_path=str((a.store / "manifest.json").resolve()),
        manifest_sha256=digest(body),
    )
    save("complete")
except BaseException as error:
    report["error"] = repr(error)
    save("failed")
    raise
finally:
    pool.close()
    store.close()
    checkpoint.close()
