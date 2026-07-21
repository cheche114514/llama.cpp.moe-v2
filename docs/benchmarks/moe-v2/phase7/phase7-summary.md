# Phase 7 summary

Phase 7 is complete on top of Phase 6 commit
`4b9ecae16e0f50d4878ffaf9f995cd4408e82fe5`.

## Implementation

- Stock, Patched-off, Full-resident-v2, and LRU-demand run through one
  `llama-bench` harness with identical model, prompt generation, batch,
  effective `n_ubatch=512`, and timing output.
- The full-resident identity mapping bypasses a redundant graph page-table
  lookup while retaining the validated model-owned static runtime.
- LRU metrics explicitly conserve required experts, hits, misses, evictions,
  expert H2D bytes, exact next-wave bytes, transfer tickets, and bank reuse.
- Cold and warm runtime cache states are separate. OS page-cache state is
  always labeled `uncontrolled-shared-host`; no physical-cold claim is made.

## Reproduction

Run inside `llama-moe-v2-dev` from `/workspace`:

```bash
scripts/moe-v2/phase7-build.sh
scripts/moe-v2/phase7-test.sh
scripts/moe-v2/phase7-sanitize.sh
scripts/moe-v2/phase7-compute-sanitize.sh
scripts/moe-v2/phase7-golden.sh
scripts/moe-v2/phase7-run.sh
scripts/moe-v2/phase7-analyze.sh
scripts/moe-v2/phase7-finalize.sh
scripts/moe-v2/phase7-audit.sh
```

Every script saves its command and raw output in this directory.

## Correctness gates

| Gate | Result |
| --- | --- |
| Fresh CUDA Release build | 699/699 |
| Dedicated MoE tests | 6/6 |
| Complete main CTest regression | 51/51, 1453.48 s |
| ASan/UBSan | 4/4 |
| Compute Sanitizer | 0 errors, 0 leaked bytes |
| Full-resident-v2 golden | Byte and numeric exact |
| LRU-demand golden | max 0.383041263, mean 0.0578490774, RMSE 0.0732805576 |
| Effective micro-batch | `n_ubatch=512` in every mode |
| Forbidden-path audit | No findings |

## Warm performance

Each warm result follows an explicit warmup and contains five measured samples.

| Mode | pp512 tok/s | tg128 tok/s | TTFT P50/P95 ms | TPOT P50/P95 ms |
| --- | ---: | ---: | ---: | ---: |
| Stock | 5121.157 | 159.036 | 99.969 / 100.909 | 6.267 / 6.358 |
| Patched-off | 5119.260 | 159.040 | 100.047 / 100.920 | 6.266 / 6.360 |
| Full-resident-v2 | 5122.479 | 158.898 | 99.923 / 100.851 | 6.270 / 6.374 |
| LRU-demand | 86.897 | 43.362 | 5916.722 / 6190.618 | 22.456 / 26.437 |

Patched-off differs from Stock by -0.0370% pp512 and +0.0025% tg128.
Full-resident-v2 differs by +0.0258% and -0.0871%. Both gates pass. The LRU
numbers are intentionally reported as measured: demand loading is still far
slower than full residence and is the baseline Phase 8 and Phase 9 must beat.

## Cold and LRU accounting

Cold means a newly constructed runtime whose LRU starts empty. It does not
mean the host OS page cache was dropped.

| Runtime state | pp512 tok/s | tg128 tok/s | Required | Hits | Misses | Evictions | Expert H2D bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 58.619 | 37.249 | 47,426 | 33,153 | 14,273 | 10,433 | 27,249,156,096 |
| Warm aggregate | 86.897 | 43.362 | 243,588 | 171,034 | 72,554 | 68,714 | 138,604,126,208 |

For both workloads, `required = hits + misses = wave_active_experts`, demand
miss bytes equal total expert H2D bytes, and ticket/reuse conservation passes.

`demand_stall_us` is 1,082,545 us for the cold workload and 8,383,621 us for
the aggregate warm workload. It measures host-visible blocking before pinned
staging or bank reuse. It is not complete device-side compute-wait time and is
not presented as such. H2D/kernel overlap remains the CUDA timestamp metric
captured by Phase 6.

Phase 7 adds no EAMC, predictive prefetch, SSD path, generic eval callback,
per-layer backend/device synchronization, or `n_ubatch` reduction.
