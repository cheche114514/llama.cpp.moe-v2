# Phase 1 Reproduction

This directory contains raw commands and results for the opt-in router
activation telemetry phase. All model runs use the original Phase 0 GGUF and
keep `n_batch=2048` and `n_ubatch=512`.

Run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase1-build.sh
scripts/moe-v2/phase1-test.sh
scripts/moe-v2/phase1-run.sh
scripts/moe-v2/phase1-audit.sh
scripts/moe-v2/phase1-finalize.sh
```

The finalizer fails unless both trace files have zero invalid IDs, every
observed row sums to `tokens_per_layer * n_expert_used`, both Patched-off and
telemetry-on golden artifacts match Phase 0 Stock byte for byte, and the
Patched-off pp512/tg128 means remain within 2% of Stock.

## Recorded result

Phase 1 passed on 2026-07-15 UTC from the fixed Phase 0 commit. The build
completed 684/684 targets. The telemetry unit test passed 1/1 and the main
CTest label passed 46/46. The full evidence is summarized in
`phase1-summary.md`; the raw command output and checksums remain in this
directory.

The target Qwen3.6-35B-A3B-UD-Q4_K_M run has 40 layers, 256 experts, and
top-k 8. It records 40 prefill observations (21 tokens per layer) and 280
decode observations (7 tokens per layer), with zero invalid IDs. Every matrix
row satisfies `sum(counts) = tokens_per_layer * 8`.

Stock, telemetry-disabled Patched-off, and telemetry-on golden logits and
companion text/token files compare byte-for-byte. Stock pp512/tg128 are
5130.822847/157.730140 tok/s; Patched-off is 5122.966069/157.727661 tok/s,
or -0.153129%/-0.001572%. Both are within the 2% gate.

This phase is telemetry only. It does not implement manifest storage, slots,
demand loading, waves, overlap, EAMC, prefetch, SSD, or sidecar persistence.
