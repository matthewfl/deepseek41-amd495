# Operator and reporting fixtures

This directory retains benchmark/reporting sources referenced by the configured
CMake targets or regression tests, plus their include dependencies. Unreferenced
one-off probes and rejected candidates are preserved in develop and the
research archive; see [archive access](../docs/archive.md).

HTTP serving measurements use tools/benchmark.py. Optional numerical GPU tests
remain separate from server startup and CPU checks.
