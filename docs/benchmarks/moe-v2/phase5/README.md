# Phase 5 evidence

This directory contains the reproducible commands and raw gate evidence for
prefill expert waves on Qwen3.6-35B-A3B-UD-Q4_K_M. The target run uses 48 slots
per bank, two banks, and the Phase 2 HostRamStore. `n_ubatch` remains 512.

Evidence groups:

- `configure-*`, `build-*`, and `cmake-cache.txt`: CUDA Release build.
- `unit-test-*` and `ctest-*`: six dedicated MoE tests and the complete
  main-label 51-test regression suite.
- `sanitize-*` and `compute-sanitizer-*`: ASan/UBSan and CUDA memcheck.
- `patched-off-*`: same-source disabled-path golden and three-run benchmark.
- `demand-waves-*`: target golden, prompt timing, graph shape, and runtime
  counters for non-empty/empty waves, H2D bytes, cache events, and failures.
- `golden-*`, `wave-gate.txt`, and `performance-*`: derived gates.
- `forbidden-path-audit.txt`: generic callback, batch reduction, broad
  synchronization, global runtime, EAMC/prefetch, and SSD audit.

Phase 5 is a correctness gate. Its prompt speed is not the Phase 7 credible
cold/warm LRU baseline, and it makes no H2D/compute overlap claim.
