"""Real native experts: preferences must not pin allocations under pressure."""

import argparse
import gc
import json
import weakref
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool
from ds41_expert_versions import ExpertVersion

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--catalog", required=True)
args = parser.parse_args()
checkpoint = NativeCheckpoint(args.catalog)
size = 18_800_640
pool = GpuExpertPool(checkpoint, gpu_budget=2 * size)
keys = [("main", 0, i) for i in range(3)]
try:
    for key in keys[:2]:
        with pool.acquire(key):
            pass
    pool.set_preferred_versions([ExpertVersion(keys[0])])
    lease = pool.acquire(keys[2])
    try:
        assert keys[0] in pool._versions and keys[1] not in pool._versions
        module = weakref.ref(pool._versions[keys[0]].module)
        pool.set_budget(size, reclaim=True)
        gc.collect()
        assert module() is None, "preferred allocation survived required reclamation"
        assert keys[2] in pool._versions, "live lease evicted"
    finally:
        lease.close()
    pool.set_budget(0, reclaim=True)
    assert pool.stats()["resident_payload_bytes"] == 0
    pool.close()
    assert pool.stats()["preferred_versions"] == 0
    print(
        json.dumps(
            {
                "status": "PASS",
                "cold_evicted_first": True,
                "preferred_reclaimed_under_pressure": True,
                "live_lease_preserved": True,
                "pool": pool.stats(),
            },
            indent=2,
        )
    )
finally:
    pool.close()
    checkpoint.close()
