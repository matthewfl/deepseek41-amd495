"""C++ range validator against synthetic source, known payload hashes, rejects."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from catalog_fixture import make_checkpoint
from ds41_hot_index import export_ranges, _builder

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    source = tmp / "source"
    _, _, expected = make_checkpoint(source)
    catalog = tmp / "catalog.sqlite"
    _builder.build_catalog(source, catalog, "fixture-revision")
    manifest = export_ranges(catalog, [("main", 0, 1)])
    index = tmp / "index.json"
    index.write_text(json.dumps(manifest))
    args = [
        str(root / "build/check-hot-index-cpp"),
        str(index),
        manifest["source_identity"],
        "0",
        "1",
        "64",
        "32",
        "read",
    ]
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    report = json.loads(result.stdout)
    wanted = [
        hashlib.sha256(expected[p["tensor"]]).hexdigest()
        for p in manifest["experts"][0]["parts"]
    ]
    assert report["part_sha256"] == wanted
    assert report["payload_read_bytes"] == sum(
        p["bytes"] for p in manifest["experts"][0]["parts"]
    )
    badargs = args.copy()
    badargs[2] = "0" * 64
    assert subprocess.run(badargs, capture_output=True).returncode == 1
    manifest["experts"][0]["parts"][0]["offset"] += 1
    index.write_text(json.dumps(manifest))
    assert subprocess.run(args, capture_output=True).returncode == 1
    manifest["experts"][0]["parts"][0]["offset"] -= 1
    manifest["experts"][0]["parts"][0]["header_sha256"] = "0" * 64
    index.write_text(json.dumps(manifest))
    assert subprocess.run(args, capture_output=True).returncode == 1
    print(
        json.dumps(
            dict(
                status="component_pass",
                known_payload_sha256_exact=6,
                wrong_identity_rejected=True,
                wrong_offset_rejected=True,
                wrong_header_hash_rejected=True,
                payload_read_bytes=report["payload_read_bytes"],
            )
        )
    )
