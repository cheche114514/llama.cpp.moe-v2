# Phase 2 Summary

Date: 2026-07-15 UTC

Branch: `moe-v2`

Baseline: `14d3ba45f3369e75a308212399cfada5d349883b`

Phase commit: recorded by the Git commit that follows this evidence.

## Scope

Phase 2 adds storage correctness only: an offline physical expert repacker, a
strict embedded manifest, and an ordinary-DRAM HostRamStore. It does not alter
model tensor placement or graph execution. No GPU slot, page table, runtime
H2D, demand scheduler, eviction, expert wave, EAMC, prefetch, or SSD tier is
implemented in this phase.

The target model for this and later validation is
`/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, SHA-256
`ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`.

## Changed files

- Store schema, repack, validation, and HostRamStore:
  `src/llama-moe-store.{h,cpp}`.
- Offline interface: `tools/moe-repack/{CMakeLists.txt,main.cpp}`.
- Fault and round-trip tests: `tests/test-moe-store.cpp`.
- Build registration: `src/CMakeLists.txt`, `tools/CMakeLists.txt`, and
  `tests/CMakeLists.txt`.
- Architecture and integration records: `docs/architecture.md`,
  `docs/integration-map.md`, and `docs/v2-progress.md`.

## Commands and build gate

All commands ran in `llama-moe-v2-dev`, with `/workspace` mapped to this
repository:

```sh
scripts/moe-v2/phase2-build.sh
scripts/moe-v2/phase2-test.sh
scripts/moe-v2/phase2-sanitize.sh
scripts/moe-v2/phase2-repack.sh
scripts/moe-v2/phase2-run.sh
scripts/moe-v2/phase2-finalize.sh
scripts/moe-v2/phase2-audit.sh
```

Results:

- CUDA Release build: 689/689 targets, compute capability 8.9.
- Dedicated Phase 1/2 tests: 2/2.
- Main CTest label: 47/47; `test-backend-ops` took 1423.62 seconds.
- Main CTest total: 1688.86 seconds.
- ASan+UBSan `test-moe-store`: 1/1.
- Final zero-layer fault-test incremental rebuild and rerun: 1/1.

The fresh Phase 2 configure took 13m39.363s because it cloned CCCL 3.2.0;
the 689-target build took 1m29.859s. Exact commands and output are preserved
in the corresponding `*-command.txt` and `*-output.txt` files.

## Store correctness

The target-model repack result is:

- Architecture: `qwen35moe`; 40 layers; 256 experts; top-k 8.
- Entries: 30,720, comprising 10,240 each of gate, up, and down.
- Types: 20,480 Q4_K, 9,472 Q5_K, and 768 Q6_K slices.
- Alignment: every individual slice starts on a 4096-byte boundary.
- Store size: 19,578,359,808 bytes.
- Store SHA-256:
  `7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0`.
- Manifest table SHA-256:
  `af7bb037c558d2e5fefad5dc0b2d6cf21a0f9bf9f058231036028655cdba6fca`.
- Buffered repack and validation: 9m14.327s.
- Direct-I/O validation: 5m45.415s.
- Deterministic source/store byte comparisons: 256/256 in both runs.

Synthetic tests cover separate gate/up/down and fused gate_up/down layouts,
all target quant types, direct-I/O store load, multiple simultaneous store
objects, and explicit object destruction. Invalid source tests reject zero
layers, incomplete kinds, inconsistent expert counts, and unsupported types.
Corruption tests reject bad magic, version, endian, fingerprint, alignment,
reserved bytes, manifest checksum, overlapping/out-of-range payload, payload
checksum failure, truncation, and source mismatch.

The generated 19 GB store remains in ignored local storage at
`build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2`; only commands, raw output,
metadata, and checksums are committed.

## Disabled-path correctness and performance

Stock and Patched-off use the same model, `n_batch=2048`, `n_ubatch=512`, CUDA
device, and three-repeat benchmark contract. Patched-off never constructs a
HostRamStore. Golden logits, text, prompt, and token artifacts compare
byte-for-byte with Phase 0 Stock. The logits SHA-256 for both is
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.

| workload | Stock | Patched-off | delta |
| --- | ---: | ---: | ---: |
| pp512 (tok/s) | 5130.822847 | 5131.879858 | +0.020601% |
| tg128 (tok/s) | 157.730140 | 158.090912 | +0.228727% |

Both pass the 2% regression gate. Raw samples are in the Phase 0
`stock-bench.json` and this directory's `patched-off-bench.json`; the exact
derived comparison is `performance-comparison.json`.

## Audit and limitations

The source audit checks that Phase 2 adds no generic eval callback page fault,
`n_ubatch` assignment, backend/device synchronization, mutable runtime
singleton, full-store pinned allocation, GPU slot, EAMC, prefetch, or SSD
implementation. HostRamStore owns one ordinary host allocation and uses the
existing `llama_file` direct-I/O handling only for initial file-to-DRAM load.

The repack first access is page-cache-unclassified and the later direct-I/O
verification is not reported as an offload cold/warm benchmark. No runtime
cache, H2D, SSD byte, stall, hit-rate, overlap, TTFT, or TPOT result exists in
Phase 2, so none is claimed. Those measurements begin only after their
respective implementation gates.
