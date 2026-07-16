# Phase 4 evidence

This directory contains the reproducible commands, complete command output,
raw target-model artifacts, checksums, sanitizer reports, audits, and derived
gate results for the event-ticket LRU demand-load phase.

The accepted target is the read-only
`/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` model and the Phase 2 HostRamStore at
`build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2`. The bounded correctness
run uses 112 physical expert slots per layer and retains `n_ubatch=512`.

Evidence categories:

- `configure-*`, `build-*`, and `cmake-cache.txt`: fresh CUDA Release build.
- `unit-test-*` and `ctest-*`: dedicated MoE tests and the complete main-label
  regression suite.
- `sanitize-*`: ASan+UBSan CPU coverage for manifest/static/LRU/scheduler
  ownership and fault cases.
- `compute-sanitizer-*`: CUDA memcheck for F32/Q4_K/Q5_K/Q6_K non-identity
  slot mappings and the dedicated scheduler boundary.
- `patched-off-*`: same-commit disabled-path golden and performance evidence.
- `demand-lru-*`: bounded target golden, runtime metrics, misses, evictions,
  H2D bytes, event waits, and effective batch settings.
- `capacity-failure-*`: expected explicit failure when eight slots cannot hold
  a multi-token router working set; no `n_ubatch` reduction is attempted.
- `forbidden-path-audit.txt`: generic eval callback, broad synchronization,
  singleton, EAMC/prefetch/SSD, and full-store pinning audit.

The interrupted/contaminated CTest attempt is retained under an explicit
`attempt2-contaminated` name and is not completion evidence. Only
`ctest-output.txt` is the final regression gate.
