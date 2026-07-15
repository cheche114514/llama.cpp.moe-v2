# Phase 1 Summary

Date: 2026-07-15 UTC

Branch: `moe-v2`

Baseline: `14d3ba45f3369e75a308212399cfada5d349883b`

Phase commit: recorded by the Git commit that follows this evidence.

## Scope

Phase 1 adds an opt-in, context-owned router activation trace. It observes
the exact final top-k expert IDs used by upstream MoE computation and exports
separate prefill and decode `L x E` token-count matrices. The default path is
unchanged. Prefill data is telemetry only and is not an EAMC corpus or
prefetch signal.

The implementation retains both the strided `selected_experts` view and its
full argsort `view_src` graph allocation. This is required because the view
alone does not protect the backing allocation. CUDA capture uses the concrete
scheduler backend's host buffer type and a stride-aware asynchronous 2D D2H;
aggregation occurs at normal context synchronization. Pending bytes are
bounded per context. The fallback path synchronizes once per backend group and
ubatch, not once per MoE layer.

## Changed files

- Public option and snapshot API: `include/llama.h`, `src/llama-cparams.h`.
- Context lifecycle and synchronization boundary: `src/llama-context.h`,
  `src/llama-context.cpp`.
- Router graph registration and output lifetime: `src/llama-graph.h`,
  `src/llama-graph.cpp`.
- Telemetry implementation: `src/llama-moe-telemetry.h` and
  `src/llama-moe-telemetry.cpp`.
- CLI JSON export: `common/arg.cpp`, `common/common.cpp`, `common/common.h`,
  `examples/debug/debug.cpp`, `tools/completion/completion.cpp`.
- Build and unit test registration: `src/CMakeLists.txt`, `tests/CMakeLists.txt`,
  `tests/test-moe-telemetry.cpp`.
- Design records: `docs/architecture.md`, `docs/integration-map.md`,
  `docs/v2-progress.md`.

## Commands and build gate

All commands ran in `llama-moe-v2-dev`, with `/workspace` mapped to this
repository:

```sh
scripts/moe-v2/phase1-build.sh
scripts/moe-v2/phase1-test.sh
scripts/moe-v2/phase1-run.sh
scripts/moe-v2/phase1-finalize.sh
scripts/moe-v2/phase1-audit.sh
```

Results:

- CUDA Release build: 684/684 targets.
- Dedicated telemetry unit test: 1/1.
- Main CTest label: 46/46.
- `test-backend-ops`: 1424.68 seconds; total CTest wall time: 1521.25
  seconds.
- Build used the Phase 0 configuration: CUDA compute capability 8.9,
  `GGML_NATIVE=OFF`, `n_batch=2048`, `n_ubatch=512`.

The exact configure/build/test commands and output are in
`build-command.txt`, `build-output.txt`, `unit-test-command.txt`,
`unit-test-output.txt`, `ctest-command.txt`, and `ctest-output.txt`.

## Trace correctness

Model: `/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`.

- `n_layer=40`, `n_expert=256`, `n_expert_used=8`.
- Prefill: 40 router observations, 21 tokens per layer, zero invalid IDs.
- Decode: 280 router observations, 7 tokens per layer, zero invalid IDs.
- Every layer row satisfies `sum(counts) = tokens_per_layer * 8`.
- Duplicate selected IDs are counted with multiplicity.
- Prefill and decode matrices remain isolated.

The machine-readable traces are `prefill-trace.json` and
`prefill-decode-trace.json`. Their gate outputs are
`prefill-trace-validation.txt` and `prefill-decode-trace-validation.txt`.

## Correctness and performance

Stock and telemetry-disabled Patched-off use the same model and benchmark
contract. Stock, Patched-off, and telemetry-on golden logits, text, prompt,
and token files compare byte-for-byte. The logits SHA-256 for all three is
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.

| workload | Stock | Patched-off | delta |
| --- | ---: | ---: | ---: |
| pp512 (tok/s) | 5130.822847 | 5122.966069 | -0.153129% |
| tg128 (tok/s) | 157.730140 | 157.727661 | -0.001572% |

Both deltas pass the 2% regression gate. Raw three-sample JSON is in
`../phase0/stock-bench.json` and `patched-off-bench.json`; the derived gate is
`performance-comparison.json`.

## Audit and limitations

`forbidden-path-audit.txt` records that this phase adds no generic eval
callback page fault, no `n_ubatch` rewrite, and no EAMC/slot/prefetch/SSD or
manifest implementation. The only synchronization sites are the bounded
telemetry fallback and the normal context completion path. The `gpu-after`
snapshot was captured immediately after the benchmark and represents the
completed workload, not a claim about utilization during the entire run.

No cold OS page-cache result is claimed; the Phase 0 shared-server run was
classified as warm or page-cache-unclassified. Phase 1 has no offload runtime,
eviction, prefetch, SSD tier, or overlap metrics by design. Those are future
gated phases and must not be inferred from this telemetry evidence.
