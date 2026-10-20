# Official source ranges for asynchronous native expert upgrades

The exporter reads SQLite/catalog metadata and bounded checkpoint config/index/
safetensors headers. It never reads or converts expert payloads. It reuses
`tools/build_catalog.py` path containment, duplicate-key JSON parsing and bounded
header validation instead of introducing a new safetensors parser. It checks the
catalog's source identity against config/index hashes and catalog shard identities,
then verifies selected actual headers, stat data, geometry and absolute byte ranges.

Run with the required expected source identity:

```sh
PYTHONPATH=python .venv-reference/bin/python tools/export_hot_expert_index.py \
  --catalog cache/official-1017.sqlite \
  --output cache/official-fp4-hot-index.json --all \
  --expected-source-identity 0ad87da003e8cce38b28875ab46e2b0a4ebdc8faf521efcf2cda550360474ef6
```

For an initial bounded publication, replace `--all` with `--layer 36 --expert 76`.
The real selected manifest is checked in as
`records/official-fp4-expert36-76-ranges.json`. Output publication is no-clobber,
so choose another name for a changed source index.

Schema `ds41-official-fp4-ranges-v1` contains source identity/revision/root,
model dim/inter, format4 and ordered experts. Each expert contains six parts in
exact native pointer-table order:
`w1.weight,w3.weight,w2.weight,w1.scale,w3.scale,w2.scale`.
Each range contains canonical path, absolute offset, byte count, dtype, shape,
source file size/mtime/device/inode, safetensors data start and header SHA256.
Total bytes for the real expert are18,800,640; each weight is5,898,240 and each
scale is368,640. Official layer36/expert76 weight offsets are6,935,274,664,
6,947,071,144 and6,941,172,904 in table order; scale offsets are404,528,552,
405,265,832 and404,897,192. Exact paths/shard identity are in the JSON.

## Background worker contract

`native/ds41_official_fp4_index.h` is a CPU-only header with nlohmann JSON and
standard/POSIX dependencies. Its SHA256 implementation is reused from Lucebox
`server/src/common/gguf_inspect.cpp`; the Apache2 license is retained at
`third_party/licenses/Lucebox-Apache-2.0.txt`. No new crypto library is required.

- `ds41_official::Index(path, expected_identity, expected_dim, expected_inter)`
  checks source identity, fixed component order, main-model geometry, range bounds,
  configured model dimensions and canonical root containment.
- `index.lookup(layer,expert).parts` returns six `PinnedExpertRange` metadata
  records. The name describes the intended pinned destination, not allocated memory.
- `OpenRange(part)` opens the canonical source with `O_NOFOLLOW`, validates the
  descriptor's device/inode/size/mtime, hashes the bounded actual header, and
  verifies tensor dtype/shape/offset against it.
- `read_into(admitted_host_pointer, exact_bytes)` checks source identity before
  and after reading, handles partial reads/EINTR, and returns the loaded part's
  SHA256. It performs no hidden payload allocation. Destination must be pinned
  and admitted before the worker invokes it.

Keep the six opened descriptors through the load, check all six again after
reads and before publication, upload asynchronously, wait for upload completion
in the worker and publish the six addresses plus composite format4 only at an
allowed graph/transaction boundary. Keep old and new allocations alive until all
GPU execution and replay retire. The inference path continues running its compact
resident version throughout loading. File IO and hashes must never execute on
the inference thread.

A descriptor retains the original inode if its pathname is replaced; a later open
rejects a mismatched inode. In-place source mutation changes stat data and fails
before publication. Header hashes are not payload hashes. The exporter explicitly
marks `payload_read=false,payload_hashes_verified=false`; the worker's newly
computed payload hash identifies immutable loaded bytes, not an independently
preverified official component hash. Whole-shard provenance remains the existing
checkpoint verification record. No authenticity claim stronger than this is made.

## Validation

Five Python CPU tests pass: metadata geometry/order; expected source identity and
catalog offset tampering; source-header hash; opened-descriptor replacement
lifetime; in-place mutation and oversized range rejection. C++ synthetic source
reads reproduce all six known component SHA256 hashes exactly and reject wrong
identity, wrong offset and wrong header hash. Actual official expert36/76 C++
validation reads headers only, with **zero expert payload bytes**. Evidence:
`records/hot-expert-index-{control,cpp-control,cpp-official}.log`.

Build the C++ fixture with a vendor nlohmann include path, then run the Python
control fixture (`PYTHONPATH=python:tests`). No GPU lock or model load is required.
This delivers the loader's validated source metadata; the engine agent owns actual
pinned loading, upload, version publication and live decode integration.
