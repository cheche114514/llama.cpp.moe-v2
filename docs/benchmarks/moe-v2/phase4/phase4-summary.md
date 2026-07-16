# Phase 4 Summary

## Scope

Phase 4 starts from Phase 3 commit
`2f42c57275459233debeb386b281b52f43078529` and implements correctness-first,
bounded per-layer GPU expert slots with deterministic LRU demand loading from
the Phase 2 HostRamStore. It adds no expert waves, transfer/compute overlap,
EAMC, predictive prefetch, or SSD tier.

The target remains Qwen3.6-35B-A3B-UD-Q4_K_M on one NVIDIA L20. All commands
ran inside `llama-moe-v2-dev` with `/workspace` writable and `/models`
read-only.

## Implementation

The production graph is segmented at a dedicated MoE scheduler boundary:

```text
router segment
  -> compact contiguous logical top-k IDs
  -> dedicated callback before page-table GET_ROWS
  -> event-completed I32 D2H
  -> deterministic HostRamStore demand H2D
  -> ordered page-table publication
  -> expert segment
```

The scheduler callback is separate from the generic eval callback. Runtime,
events, pinned staging, slot groups, page tables, cache state, generation and
refcount tickets, and metrics are owned by the model and concrete CUDA device.
The router and expert segment must resolve to the same backend instance.

Each layer plan is transactional. It deduplicates exact router IDs, protects
hits, chooses first-empty then deterministic LRU victims, enqueues a complete
gate/up/down group for each miss, publishes the page table after payload H2D,
and commits only after all validation succeeds. Referenced, pending, or stale-
generation slots cannot be evicted or released.

The exact router top-k view and its argsort backing are retained across the
scheduler split. This fixes a real allocator-lifetime failure found during the
gate: retaining only the physical-ID output changed target logits even with
256 identity slots. After retaining both router tensors, 256-slot and bounded
112-slot demand logits are byte-identical to Stock.

## Build and tests

Commands:

```sh
scripts/moe-v2/phase4-build.sh
scripts/moe-v2/phase4-test.sh
scripts/moe-v2/phase4-sanitize.sh
scripts/moe-v2/phase4-compute-sanitize.sh
scripts/moe-v2/phase4-run.sh
scripts/moe-v2/phase4-finalize.sh
scripts/moe-v2/phase4-audit.sh
```

Results:

- Fresh CUDA Release build: 699/699 targets in 120.57 seconds.
- Dedicated MoE tests: 6/6.
- Main-label regression: 51/51 in 1519.12 seconds; `test-backend-ops` passed
  unchanged in 1404.27 seconds.
- ASan+UBSan: 4/4 storage/static/LRU/scheduler tests, no reported errors.
- NVIDIA Compute Sanitizer: zero errors and zero leaked bytes for the dedicated
  scheduler boundary and non-identity F32/Q4_K/Q5_K/Q6_K slot mappings.
- Quantized/non-quantized mapping comparisons remapped six IDs per type with
  zero absolute output error.

An earlier CTest attempt was interrupted after a source safety check changed.
Its child process briefly contaminated the next attempt's output while being
terminated. That output is retained under the explicit
`ctest-attempt2-contaminated-*` names and is not gate evidence. The final
`ctest-output.txt` is a clean independent 51/51 run with no `Terminated` or
failure lines.

## Target correctness

The official bounded run uses 112 slots per layer:

- Expert GPU slot allocation: 8164.66 MiB, versus 18662.04 MiB for Phase 3
  all-expert static slots.
- Non-expert CUDA model buffer: 1921.34 MiB.
- Effective `n_ubatch`: 512, unchanged.
- Scheduler graph splits: 42, representing the normal graph plus 40 explicit
  MoE boundaries. Patched-off remains 2 splits.
- Router boundaries/logical IDs: 80 / 7360.
- Cache hits/misses/evictions: 200 / 3270 / 12 (5.763689% hit rate).
- Expert H2D: 6,248,759,296 bytes (5.819611 GiB).
- Router event wait: 12,062 microseconds accumulated.
- Transfer tickets: 80.
- Capacity failures/stale ticket rejections: 0 / 0.

Stock, Patched-off, and Demand-LRU logits, generated text, prompt, and token
artifacts are byte-identical. The final-logit SHA-256 remains
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.

An eight-slot target run exits with status 1 and the explicit message
`active MoE experts exceed Phase 4 slot capacity; Phase 5 waves are required`.
It does not reduce `n_ubatch` to make the request fit.

## Performance and cache state

Patched-off pp512 is 5133.940543 tok/s versus Phase 0 Stock 5130.822847
(+0.060764%). Patched-off tg128 is 157.553899 tok/s versus Stock 157.730140
(-0.111736%). Both pass the 2% disabled-path regression gate.

The Phase 4 demand path is a correctness baseline, not the Phase 7 performance
baseline. Its fixed 21-token prompt reports 11.85 tok/s and 1771.65 ms prompt
evaluation after model/store initialization. Current-layer router D2H and H2D
are on the synchronous control path; Phase 4 neither implements nor claims
H2D/compute overlap.

The shared server's OS page cache was not dropped. The first store access is
therefore page-cache-unclassified, not claimed cold; the later eight-slot load
and Patched-off benchmark are warm. GPU boundary snapshots show 0 MiB allocated
before and after the official sequence, with 2% utilization in both snapshots.

## Limitations

- A router working set larger than one layer's slots fails explicitly; Phase 5
  must add active-expert grouping and waves without changing `n_ubatch`.
- Phase 4 uses one compute/backend stream and does not overlap next-wave H2D
  with current-wave compute; that is gated by Phase 6.
- Only one active model request/context is in supported scope. Cross-context
  concurrent use is not established by this phase.
- The HostRamStore retains all expert payload in ordinary DRAM. There is no
  runtime SSD read, EAMC corpus, EAMC eviction, or predictive prefetch.
- Demand performance, cold/warm LRU methodology, and credible stall/overlap
  metrics remain Phase 7 work after waves and asynchronous transfer pass.
