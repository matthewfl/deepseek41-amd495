#!/usr/bin/env python3
"""Export official native FP4 source ranges without reading expert payloads."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from urllib.parse import quote
from ds41_hot_index import export_ranges

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--family", choices=("main", "mtp"), default="main")
p.add_argument("--layer", type=int)
p.add_argument("--expert", type=int)
p.add_argument("--all", action="store_true")
p.add_argument("--expected-source-identity", required=True)
a = p.parse_args()
if a.all:
    if a.layer is not None or a.expert is not None:
        p.error("--all cannot select one expert")
    with sqlite3.connect(
        f'file:{quote(str(a.catalog.resolve()),safe="/")}?mode=ro', uri=True
    ) as db:
        keys = list(
            db.execute(
                "SELECT DISTINCT family,layer,expert FROM expert_parts WHERE family=? ORDER BY layer,expert",
                (a.family,),
            )
        )
else:
    if a.layer is None or a.expert is None:
        p.error("select --layer/--expert or --all")
    keys = [(a.family, a.layer, a.expert)]
result = export_ranges(
    a.catalog, keys, expected_source_identity=a.expected_source_identity
)
a.output.parent.mkdir(parents=True, exist_ok=True)
if a.output.exists():
    raise FileExistsError(a.output)
fd, temp = tempfile.mkstemp(prefix=a.output.name + ".", dir=a.output.parent)
try:
    with os.fdopen(fd, "w") as out:
        json.dump(result, out, separators=(",", ":"), sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.link(temp, a.output)
finally:
    os.unlink(temp)
print(
    json.dumps(
        dict(
            status="exported",
            experts=len(keys),
            output=str(a.output.resolve()),
            source_identity=result["source_identity"],
            payload_read=False,
        )
    )
)
