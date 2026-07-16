# Phase 3 Summary

Date: 2026-07-16 UTC

Branch: `moe-v2`

Baseline: `14d3ba45f3369e75a308212399cfada5d349883b`

Phase commit: recorded by the Git commit containing this evidence.

## Scope

Phase 3 proves static GPU slot, page-table, and existing expert-kernel
correctness. It is a full-resident correctness stage: all 256 experts in each
of 40 layers have immutable slots. It does not implement bounded capacity,
runtime I/O, demand misses, replacement, waves, EAMC, prefetch, or SSD.

The fixed target is `/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, SHA-256
`ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`.
The expert store SHA-256 is
`7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0`.

## Design and ownership

`--moe-static-slots STORE` maps to the typed model parameter
`moe_static_slots_path`. The model owns the copied path and one optional
`llama_moe_static_runtime`; no runtime state is process-global.

When enabled, original expert weights remain CPU-mapped. After normal model
loading, the runtime hashes the exact one-file GGUF, opens and fully validates
HostRamStore, allocates one GPU buffer containing all slot tensors and I32 page
tables, uploads complete expert groups, and then replaces the model layer's
expert pointers. HostRamStore remains ordinary DRAM backing for the model
lifetime. No store method is called by graph execution.

Router top-k IDs remain logical for telemetry and routing weights. Before
slot-backed expert operations, the graph uses device `CONT -> RESHAPE ->
GET_ROWS -> RESHAPE` to map logical IDs through the page table. Phase 3 uses a
complete identity table in production. A CUDA unit uses reversed physical slot
order to verify a real non-identity mapping.

## Commands and build gate

All commands ran in `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase3-build.sh
scripts/moe-v2/phase3-test.sh
scripts/moe-v2/phase3-sanitize.sh
scripts/moe-v2/phase3-compute-sanitize.sh
scripts/moe-v2/phase3-run.sh
scripts/moe-v2/phase3-finalize.sh
scripts/moe-v2/phase3-audit.sh
```

Results:

- Fresh CUDA Release configure: 1m5.266s.
- CUDA Release build: 694/694 targets in 1m18.891s, compute capability 8.9.
- Dedicated MoE tests: 4/4.
- Main CTest label: 49/49; `test-backend-ops` took 1405.75 seconds.
- Main CTest total: 1536.82 seconds.
- ASan+UBSan store/page-table tests: 2/2.
- Compute Sanitizer memcheck: zero errors and zero leaked bytes.
- CUDA non-identity remap: six IDs, `max_abs_error=0`.

## Target-model gate

The static target run recorded:

- CPU-mapped source model buffer: 20,699.72 MiB.
- Non-expert CUDA model buffer: 1,921.34 MiB.
- Static GPU slot/page-table buffer: 18,662.04 MiB.
- HostRamStore allocation: 18,671.38 MiB.
- Layers: 40; logical experts: 256; slots per layer: 256.
- Static load plus golden run wall time: 3m51.382s.
- Context `n_batch=2048`, `n_ubatch=512`; no slot-derived reduction.
- Reserved CUDA compute buffer: 499.02 MiB; graph splits: 2.

Stock, same-commit full-resident, and static-slot `.bin`, `.txt`, prompt, and
token files compare byte-for-byte. Their logits SHA-256 is
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.

## Disabled-path performance

Patched-off does not provide `--moe-static-slots`, so it allocates no store,
slots, page table, or runtime. It uses the Phase 0 batch contract and three
repeats.

| workload | Stock | Patched-off | delta |
| --- | ---: | ---: | ---: |
| pp512 (tok/s) | 5130.822847 | 5139.201883 | +0.163308% |
| tg128 (tok/s) | 157.730140 | 157.613596 | -0.073888% |

Both pass the 2% regression gate.

## Fault gates and limitations

Page-table tests reject empty dimensions, duplicate and out-of-range logical
experts, incomplete full-resident tables, absent lookups, and out-of-range
lookups. Store corruption and source fingerprint gates remain covered by Phase
2 and are rerun in the Phase 3 dedicated, sanitizer, and main test sets.

This implementation currently supports one CUDA device, qwen35moe, one
file-backed GGUF, the complete Phase 2 expert store, no MTP side model, and no
separate expert bias/scale tensors. Unsupported combinations fail during model
loading.

Phase 3 does not reduce expert VRAM: the target slots alone use about 18.7 GiB,
so this path cannot run on a 10 GB GPU. It establishes the numerical and
lifecycle foundation for Phase 4 bounded slots. No cold/warm cache, hit rate,
stall, H2D overlap, TTFT/TPOT, EAMC, prefetch, or SSD result is claimed here.
