# Unified per-layer cache gate

This directory records the post-Phase-9 correction that changes the demand
runtime from two independent LRUs to one shared per-layer LRU. The GPU
allocation is unchanged: `s48` means 48 experts per Prefill wave and 96 shared
physical cache slots per layer. The model is
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` and the HostRamStore is the Phase 2 store.

## Formal LRU run

The reproducible command is in `formal-benchmark-command.txt`. It runs one
complete corpus repetition with 64 history and 32 measured requests:

- prompt/decode: 1024/256 tokens
- `n_ctx=2048`, `n_batch=2048`, `n_ubatch=512`, decode batch 1
- greedy sampling, seed 42
- `s48`, shared cache 96 slots/layer
- result time: `2026-07-22 12:45:49 +0800` (Beijing)

The result is complete and passed the 10 GiB target-process VRAM gate. The
human-readable and structured results are `summary.txt` and `summary.json` in
the result directory below `bench-results/`.

The raw runner JSON retains the legacy key `slots_per_layer_per_bank` because
the formal process started before the runner was relinked for the metadata-only
field rename. The loaded runtime log is authoritative and reports
`slots_per_wave=48 shared_cache_slots=96 transfer_pipelines=2`; the compatible
summarizer maps the legacy key to this layout. Raw JSON and checksums were not
rewritten. The runner was relinked after the run and now emits
`slots_per_prefill_wave`, `shared_cache_slots_per_layer`, and
`transfer_pipelines` directly.

## Before/after

The comparison is in `formal-comparison.json`.

| Metric | Previous two-LRU s48 | Shared-cache s48 |
| --- | ---: | ---: |
| Prefill | 84.11 tok/s | 88.96 tok/s |
| Decode | 30.70 tok/s | 50.11 tok/s |
| Decode TPOT | 32.505 ms | 19.885 ms |
| Decode hit rate | 73.2% | 87.8% |
| Decode misses | 702,646 | 319,688 |
| Decode H2D | 1251.29 GiB | 569.06 GiB |
| Peak target VRAM | 9920 MiB | 9920 MiB |

Output token streams are byte-identical. The short golden numeric comparison
is in `lru-golden-numeric.txt`; the target runtime log reports zero stale,
capacity, transfer, and compute failures.

## EAMC checks

`eamc-only-*` and `eamc-prefetch-*` are the s48 two-request target checks.
They produce identical logits and preserve two request-level EAM appends.
The short s8 pressure check is in `eamc-prefetch-s8-*`; it is deliberately
smaller than the formal run so the shared cache has legal eviction pressure.
It records 148 speculative H2D submissions/completions and 60 useful hits.

## Verification

`ctest-output.txt` contains the seven CUDA MoE tests. `sanitize-output.txt`
contains the four ASan/UBSan MoE tests. `forbidden-path-audit.txt` records the
source audit for generic eval callbacks, `n_ubatch=1`, device-wide
synchronization, SSD demand reads, and process-global runtime state.
