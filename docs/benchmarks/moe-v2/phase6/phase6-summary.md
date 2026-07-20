# Phase 6 summary

Phase 6 is complete on top of Phase 5 commit
`1b58c6d5aa8ea1e498b5376309b82b3460d5187a`.

## Implementation

- A model/device-owned second backend provides the CUDA transfer stream.
- Two 48-slot banks use per-bank transfer-ready and compute-done events.
- Generation tickets enforce
  `transfer_pending -> transfer_ready -> compute_queued`.
- Expert payloads move from ordinary HostRamStore memory through bounded
  per-bank pinned staging.
- Route controls are published on the transfer stream, and compute waits only
  for the bank it consumes.
- The transfer stream waits for compute-done before bank reuse.
- Once exact router IDs are known, the runtime schedules the exact next wave's
  H2D into the other bank while the current wave computes.

The last item is deterministic intra-layer wave lookahead. It is not EAMC,
does not predict experts, and does not create the Phase 9 multi-layer prefetch
queue. Phase 6 adds no SSD path, does not reduce `n_ubatch`, and does not use a
generic eval callback or per-layer backend/device synchronization.

## Reproduction

Run inside the `llama-moe-v2-dev` container from `/workspace`:

```bash
scripts/moe-v2/phase6-build.sh
scripts/moe-v2/phase6-test.sh
scripts/moe-v2/phase6-sanitize.sh
scripts/moe-v2/phase6-compute-sanitize.sh
scripts/moe-v2/phase6-run.sh
scripts/moe-v2/phase6-timeline.sh
scripts/moe-v2/phase6-finalize.sh
scripts/moe-v2/phase6-audit.sh
```

Each script records its full command and raw output in this directory.

## Gate results

| Gate | Result |
| --- | --- |
| Fresh CUDA Release build | 699/699 |
| Dedicated MoE tests | 6/6 |
| Complete main CTest regression | 51/51, 1494.21 s |
| ASan/UBSan | 4/4 |
| Compute Sanitizer | 0 errors, 0 leaked bytes |
| Golden prompt/tokens/top-1 | Exact / exact / ID 271 |
| Golden numeric delta | max 0.383041263, mean 0.0578490774, RMSE 0.0732805576 |
| Effective micro-batch | `n_ubatch=512` |
| Ticket/fault counters | 200 transfer waits, 200 compute tickets, 198 safe bank reuses, zero failures |
| Exact wave lookahead | 43 waves, 1,785,782,272 expert H2D bytes |
| Patched-off pp512 | 5127.557852 tok/s, -0.063635% versus Stock |
| Patched-off tg128 | 157.505353 tok/s, -0.142514% versus Stock |
| Nsight device overlap | 21,566,867 ns, ratio 0.028435682 (2.8436%) |

The formal Nsight workload is a fixed 482-token prefill prompt. It contains
23,342 expert H2D intervals on the transfer stream, with 14,597,111,152 bytes
and 758,443,803 ns of H2D device time. The 2.8436% overlap ratio passes the 1%
Phase 6 gate. The earlier 21-token trace is retained separately because it is
too short to characterize prefill overlap.

The target correctness run's `7.44 tok/s` prompt speed is not a Phase 7
performance claim. Cold/warm LRU performance measurement remains Phase 7.
