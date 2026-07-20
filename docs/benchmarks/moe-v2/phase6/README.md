# Phase 6 evidence

This directory contains reproducible commands and raw gate evidence for real
host-to-device transfer and expert-compute overlap on
Qwen3.6-35B-A3B-UD-Q4_K_M. The target uses 48 slots per bank, two banks, and
the Phase 2 HostRamStore. `n_ubatch` remains 512.

Evidence groups:

- `configure-*`, `build-*`, and `cmake-cache.txt`: fresh CUDA Release build.
- `unit-test-*` and `ctest-*`: dedicated MoE and complete main regression.
- `sanitize-*` and `compute-sanitizer-*`: CPU and CUDA memory safety.
- `patched-off-*`: same-source disabled-path golden and benchmark.
- `demand-overlap-*`: target golden and runtime event-ticket counters.
- `timeline-*`: Nsight Systems device-side CUDA memcpy/kernel trace and the
  measured overlap derivation. The formal timeline workload repeats the
  fixed prompt to 482 tokens so prefill compute is visible; the 21-token trace
  is retained as `timeline-overlap-21-token.txt` for comparison.
- `golden-*`, `async-gate.txt`, and `performance-*`: derived gates.
- `forbidden-path-audit.txt`: forbidden-path and ownership audit.

Phase 6 is an overlap correctness gate. Its target prompt speed is not the
Phase 7 cold/warm LRU performance baseline.
