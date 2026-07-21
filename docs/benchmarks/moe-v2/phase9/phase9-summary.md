# Phase 9 summary

Phase 9 is complete as an experimental, decode-only EAMC predictive-prefetch
implementation on top of Phase 8 commit
`81282b3f08d51a7ed5679ab43491adb96c8893ca`.

The performance-promotion gate did not pass. EAMC prefetch remains disabled by
default and LRU remains the default demand policy.

## Implementation

- One batch-1 decode router boundary performs one EAMC query. The query
  aggregates positive historical neighbors once, normalizes each pEAM row
  once, and applies layer proximity once across the priority matrix.
- The predictor emits top experts for the next four layers into a bounded
  model-owned priority queue. Request epoch, prediction generation, target
  layer, and logical expert identify work. Duplicate work is coalesced and
  superseded or late queued work is canceled before submission.
- Direct demand bypasses the speculative queue and is submitted first. The
  first implementation permits one speculative H2D in flight, bounding both
  pinned memory and non-cancelable CUDA work.
- Speculative cache admission has zero compute references and does not pin a
  slot. A generation ticket protects one complete HostRamStore expert-group
  upload through a dedicated reusable pinned buffer and backend event.
- A target-layer demand waits only for its relevant task event. Matching work
  becomes an ordinary resident hit. Work not used at its predicted boundary is
  retained as an evictable resident and its transfer bytes are counted as
  wasted for that prediction.
- Prediction set precision/recall is separate from transfer submission and
  cache-hit precision. Request end/cancel and context destruction drain the
  request epoch at a safe point. No token-hot-path sidecar write exists.
- Prefill receives a null EAMC request pointer and cannot create or consume a
  prediction, queue task, speculative admission, or transfer.

## Reproduction

Run inside `llama-moe-v2-dev` from `/workspace`:

```bash
BUILD_DIR=build-phase9-gate scripts/moe-v2/phase9-build.sh
BUILD_DIR=build-phase9-gate scripts/moe-v2/phase9-test.sh
BUILD_DIR=build-phase9-sanitize-final scripts/moe-v2/phase9-sanitize.sh
BUILD_DIR=build-phase9-gate scripts/moe-v2/phase9-compute-sanitize.sh
BUILD_DIR=build-phase9-gate scripts/moe-v2/phase9-golden.sh
BUILD_DIR=build-phase9-gate scripts/moe-v2/phase9-run.sh
scripts/moe-v2/phase9-finalize.sh
scripts/moe-v2/phase9-audit.sh
```

Every command, stdout/stderr stream, raw logits file, JSON result, hash, and
source audit is stored in this directory.

## Correctness and regression gates

| Gate | Result |
| --- | --- |
| Fresh CUDA Release build | 704/704, no compiler warnings |
| Dedicated MoE tests | 7/7 |
| Complete main CTest regression | 52/52, 1685.49 s |
| ASan/UBSan | 5/5 |
| Compute Sanitizer | 0 errors, 0 leaked bytes |
| Prefill EAMC/prefetch operations | All zero |
| Empty-corpus predictive work | All zero |
| EAMC-only vs EAMC+prefetch tokens/logits | Byte exact |
| Prefill EAMC-enabled vs LRU logits | Byte exact |
| Demand metric conservation | PASS in both populated-corpus modes |
| Patched-off vs Stock | -0.010% pp512, -0.698% tg128; 2% gate PASS |
| Forbidden paths | No findings |

The populated-corpus harness executes two complete semantic requests in one
model/context. Each request has 16 decode tokens across 40 MoE layers. It
clears request memory between requests while retaining the model-owned corpus,
so the first request seeds one complete rEAM and only the second request can
predict. Both modes produce the same 16 tokens on both requests and the same
final logits SHA-256:
`e44ea848a60a85cb1312216868901e661cbb0db995636f4cf000f87e74a3b92a`.

## Prediction and transfer results

| Metric | EAMC+prefetch |
| --- | ---: |
| Decode observations / corpus queries / appends | 1280 / 1280 / 2 |
| Generated future-layer tasks | 19200 |
| Queue peak / in-flight peak | 32 / 1 |
| Coalesced / canceled-late tasks | 305 / 96 |
| Prediction candidates / true positives / actual experts | 4992 / 2402 / 4992 |
| Prediction precision / recall / coverage | 48.117% / 48.117% / 48.117% |
| Submitted / completed / transfer hits | 5 / 5 / 1 |
| Transfer precision / useful ratio | 20.000% / 20.000% |
| Submission coverage / useful coverage | 0.100% / 0.020% |
| Late task rate | 0.500% |
| Predictive H2D bytes | 9502720 |
| Useful / wasted H2D bytes | 1900544 / 7602176 |

Useful plus wasted bytes equals submitted predictive H2D bytes exactly. The
five speculative transfers share the established Phase 6 asynchronous
transfer lane. Phase 6 measured 2.8435682% aggregate H2D/kernel overlap on the
target prefill trace; Phase 9 does not claim a new prefetch-specific overlap
ratio because the five predictive copies are not separately marked in the
device trace.

## Performance decision

The second request is the populated-corpus, runtime-warm measurement. Both
modes use the same model, prompt, greedy sampler, 16 decode tokens, 48 slots,
`n_batch=512`, and `n_ubatch=512`. The OS page cache is warm after the required
model/store validation; no privileged global cache drop is claimed.

| Metric | EAMC-only | EAMC+prefetch | Delta |
| --- | ---: | ---: | ---: |
| TTFT | 129.870 ms | 158.337 ms | +21.920% |
| TPOT P50 | 19.268 ms | 20.256 ms | +5.128% |
| TPOT P95 | 43.799 ms | 50.275 ms | +14.786% |
| TPOT mean | 22.335 ms | 23.269 ms | +4.180% |
| Host-visible demand stall | 5802 us | 5497 us | -5.257% |

Demand stall decreased slightly, but TTFT and every reported TPOT statistic
regressed. The source recommendation requires stable demand-stall and TPOT
improvement before promotion. Therefore `moe_eamc_prefetch=false` remains the
default. This phase validates the complete execution and accounting path; it
does not claim a performance win.

## Known limitations

- EAMC and predictive prefetch support one active semantic request and batch-1
  decode. Interactive multi-turn and concurrent contexts remain unsupported.
- The in-memory corpus has no sidecar persistence. This avoids hot-path I/O but
  means process restart loses history.
- One speculative transfer may be in flight. The bound protects demand from a
  long non-cancelable CUDA backlog but limits coverage.
- The tested identical-request workload achieved only 48.117% prediction-set
  precision and 20% submitted-transfer precision. Confidence calibration,
  admission thresholds, and richer corpora require later work before default
  enablement.
- Predictor query time is included in TTFT/TPOT but is not yet exported as a
  separate microsecond counter.
- Phase 9 adds no SSD tier and does not begin Phase 10.
