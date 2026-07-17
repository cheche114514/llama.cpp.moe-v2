# Phase 5 Summary

## Scope

Phase 5 starts from Phase 4 commit `7d7da49f905a5b64481d7ec25448bc60573d16ee`
and adds prefill expert waves without changing `n_ubatch`. It adds no EAMC,
predictive prefetch, SSD tier, or overlap claim.

## Implementation

The exact upstream top-k IDs and normalized weights are planned into
deterministic first-seen expert waves. Active tokens are packed while the
top-k dimension is retained. Every packed token uses distinct physical IDs;
inactive routes receive a safe ID and exact-zero presence weight. Existing
gate/up/down `MUL_MAT_ID` kernels run on alternating model-owned slot banks,
and results scatter to their original `(token, top-k position)` before the
upstream ordered aggregation.

A single-wave graph uses the Phase 4 page-table path. Multi-wave control
tensors are graph-local output-retained leaves. A diagnostic caught and fixed
an input-copy ownership bug that published masks to a tensor the expert split
did not read; the broken path had four zero layer-0 wave sums. The accepted
path reports `10.369209 + 9.104933 + 1.525857 + 0 = 21.000000`.

## Verification

Commands:

```sh
scripts/moe-v2/phase5-build.sh
scripts/moe-v2/phase5-test.sh
scripts/moe-v2/phase5-sanitize.sh
scripts/moe-v2/phase5-compute-sanitize.sh
scripts/moe-v2/phase5-run.sh
scripts/moe-v2/phase5-finalize.sh
scripts/moe-v2/phase5-audit.sh
```

Results:

- CUDA build: 310 generated steps in the final complete build pass.
- Dedicated MoE tests: 6/6.
- Main-label regression: 51/51 in 1581.00 seconds; `test-backend-ops` passed
  in 1500.47 seconds.
- ASan+UBSan: 4/4. Compute Sanitizer: zero errors and zero leaked bytes.
- Patched-off: pp512 5133.108416 tok/s and tg128 157.772355 tok/s, respectively
  +0.044546% and +0.026764% versus Phase 0 Stock.

## Target gate

The 48-slot target allocated 6998.41 MiB for two expert banks plus 1921.34 MiB
for non-expert model weights. It retained `n_ubatch=512` and executed 123
non-empty plus 77 empty graph waves, with maximum three actual non-empty waves
per layer. Cache counters were 128 hits, 3350 misses, and 516 evictions. Expert
H2D was 6,401,081,344 bytes; capacity failures and stale tickets were zero.

Prompt and input-token artifacts match Patched-off exactly and both final
logit vectors have top-1 ID 271. Bounded quantized remap/wave numerical error is
max absolute 0.383041263, mean absolute 0.0578490774, and RMSE 0.0732805576,
passing thresholds 0.5, 0.1, and 0.12. The fixed prompt ran at 11.58 tok/s.

The OS page cache was not dropped, so this is not labeled cold. Route-map
publication and wave compute remain serialized; real transfer/compute overlap
is Phase 6 work.
