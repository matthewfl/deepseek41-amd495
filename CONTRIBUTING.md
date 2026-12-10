# Contributing

Create feature branches from `master` and open pull requests against `master`. It contains the supported standalone runtime. Historical experiments are indexed in [the research archive](docs/archive.md); local experiment branches are not required to build or run the server.

## CPU checks

On Ubuntu, install `build-essential`, CMake 3.24 or newer, Ninja, Python 3 with NumPy, SQLite development headers, OpenSSL development headers, and liburing development headers:

```sh
sudo apt-get install build-essential cmake ninja-build python3 python3-numpy libsqlite3-dev libssl-dev liburing-dev
DS41_BUILD_JOBS=2 ./scripts/check.sh
```

This configures `build/cpu` with the server, GPU fixtures, and benchmarks disabled, builds the CPU targets, and runs the tests labeled `cpu`. The Engram I/O CPU fixtures link liburing, so `liburing-dev` is required even with the server disabled. It does not download model weights, initialize a GPU, or require ROCm. The confidence-analysis Python checks also import NumPy. The CPU workflow runs this same script on pull requests. The reusable Engram scratch fixture reports a skip when the kernel or sandbox does not permit io_uring; other failures remain test failures.

The CPU fixtures use real `mlock`, including 64 MiB quantization arenas. Run
with a memlock allowance of at least **256 MiB**, or unlimited. `scripts/check.sh`
checks this before building so a low limit produces one actionable error instead
of many allocator assertions. These tests do not fall back to pageable memory.

```sh
ulimit -l                 # KiB; require >=262144 or unlimited
ulimit -l unlimited       # Works when the inherited hard limit permits it
```

When the hard limit is lower, an administrator can raise the limit for the
current shell only, then run the checks as the ordinary user:

```sh
sudo prlimit --pid "$$" --memlock=unlimited:unlimited
./scripts/check.sh
```

CI applies that command in the same workflow step as the build/test script;
a limit changed in a different shell step would not propagate. It does not run
the build/tests as root or alter system-wide limits.

Both `scripts/check.sh` and `scripts/build.sh` accept `DS41_BUILD_JOBS`, a positive integer. The default is 32 for the development machine; CI uses 2 to fit its runner. Set a lower value on smaller machines. `scripts/build.sh` builds the native server and checkpoint converter in `build/server` and requires the supported ROCm toolchain and hardware described in the README.

## Changes and validation

Keep changes focused and describe the observed behavior, implementation, and checks performed. Run the CPU checks for source changes. For GPU changes, report the relevant synthetic correctness fixtures and device/toolchain; CPU CI does not validate GPU arithmetic or serving performance. Coordinate shared GPU work rather than running benchmarks concurrently. Performance claims require the documented qualification procedure and complete results, not an isolated kernel timing.

Preserve checkpoint formats, numerical contracts, rollback behavior, memory admission, and third-party notices. Add a regression check for a behavior change when it gives an independent correctness oracle. Keep model payloads, local configuration, credentials, generated build files, and machine-specific paths out of commits. Refer to repository-relative paths in reusable tools and examples.
