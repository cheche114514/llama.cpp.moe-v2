# Phase 8 summary

Phase 8 is complete on top of Phase 7 commit
`8481dbb37c998b389b4fbbf8b2c3a9aefbc2b312`.

## Implementation

- A model/device-owned, mutex-protected in-memory EAMC stores fixed-size
  complete decode request matrices.
- A context-owned semantic request spans all prefill chunks and decode calls.
  Prefill passes no request state into the EAMC path; batch-1 decode accumulates
  exact `L x E` top-k token counts.
- Partial current requests match complete historical requests over observed
  rows. Positive neighbors are aggregated, each row is normalized once, and
  layer proximity is applied once during priority extraction.
- Full-corpus insertion replaces the most similar historical request. It does
  not use FIFO.
- Optional EAMC priority changes only the legal LRU victim. Required experts,
  slot safety, transfers, page tables, and expert compute are unchanged.
- Phase 8 creates no predictive prefetch task and performs no sidecar I/O.

## Reproduction

Run inside `llama-moe-v2-dev` from `/workspace`:

```bash
BUILD_DIR=build-phase8-final scripts/moe-v2/phase8-build.sh
BUILD_DIR=build-phase8-final scripts/moe-v2/phase8-test.sh
BUILD_DIR=build-phase8-sanitize-final scripts/moe-v2/phase8-sanitize.sh
BUILD_DIR=build-phase8-final scripts/moe-v2/phase8-compute-sanitize.sh
BUILD_DIR=build-phase8-final scripts/moe-v2/phase8-golden.sh
BUILD_DIR=build-phase8-final scripts/moe-v2/phase8-run.sh
scripts/moe-v2/phase8-finalize.sh
scripts/moe-v2/phase8-audit.sh
```

Each script saves its command and complete output in this directory.

## Gate results

| Gate | Result |
| --- | --- |
| Fresh CUDA Release build | 702/702 |
| Dedicated MoE tests | 7/7 |
| Complete main CTest regression | 52/52, 1487.40 s |
| ASan/UBSan | 5/5 |
| Compute Sanitizer | 0 errors, 0 leaked bytes |
| EAMC-prefill vs LRU golden | Byte exact |
| LRU/EAMC numeric vs Patched-off | max 0.383041263, mean 0.0578490774, RMSE 0.0732805576 |
| Target prefill EAMC operations | All zero |
| Target request-level decode | 2 decode calls, 80 layer observations, 1 corpus append |
| EAMC predictive prefetch/sidecar | 0 tasks / 0 writes |
| Patched-off parity | +0.231% pp512, -0.284% tg128 versus Stock |
| Forbidden-path audit | No findings |

The target lifecycle run is the first request in an empty in-memory corpus, so
it correctly has no neighbor aggregation or EAMC victim selection. Populated
corpus behavior is deterministic in `test-moe-eamc`: it covers multiple
neighbors, row normalization, one proximity application, and a victim choice
that differs from pure LRU without changing the miss or required-expert set.

## Scope limits

- EAMC is batch-1 decode only and permits one active semantic request for the
  initial single-model/single-device topology.
- The corpus is memory-only; there is no persistence or synchronous sidecar
  write.
- The completion integration supports one noninteractive request and rejects
  interactive multi-turn mode until per-turn boundaries are explicit.
- Phase 8 is EAMC-only eviction. Future-layer priority queues, speculative
  transfer, cancellation, and prefetch metrics remain Phase 9.
