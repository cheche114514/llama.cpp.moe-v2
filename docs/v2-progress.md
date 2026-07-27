# MoE Offload v2 Progress

Last updated: 2026-07-21 UTC

This document is the authoritative completion record for the v2 worktree. A
phase is complete only after its implementation, required tests, raw results,
and Git commit all exist in this repository. Plans and results from input
directories are not completion evidence.

## Fixed scope

- Upstream baseline: `14d3ba45f3369e75a308212399cfada5d349883b`
- Upstream subject: `metal : add Q2_0 support (#25419)`
- Development branch: `moe-v2`
- Baseline tag: `v2-upstream-baseline-20260714`
- Initial target: one model, one process, one NVIDIA GPU, one active request
- First EAMC target: batch-1 decode only
- First backing store: host DRAM
- Default state: offload disabled

The source was cloned from `https://github.com/ggml-org/llama.cpp.git`. The
archived `llama.cpp-master`, `llama.cpp.offload-master`, and
`MoE-Infinity-main` trees are read-only inputs, not the v2 code baseline.

## Non-negotiable invariants

1. Prefill never queries, updates, or persists an EAMC corpus in the first
   production version.
2. Prefill records only low-overhead, exact router activation telemetry.
3. Prefill capacity is handled with active-expert grouping and expert waves.
   Slot capacity must not force `n_ubatch` to 1.
4. Decode EAM state spans all decode tokens in one semantic user request.
   One `llama_decode` call is not one request.
5. EAM entries are token counts in an `L x E` layout, not a deduplicated set.
6. Decode EAMC replacement removes the history entry most similar to the new
   complete request, not the oldest entry.
7. pEAM construction performs neighbor aggregation and per-row normalization
   once. Layer proximity is applied once when queue priority is produced.
8. EAMC prefetch means future-layer tasks are submitted to a priority queue.
   Current-layer demand loading or victim selection alone is not prefetch.
9. Demand work has higher priority than speculative prefetch, and stale
   prefetch work can be canceled or deprioritized.
10. No generic graph eval callback is used as the production page-fault path.
11. No MoE layer performs a full backend or device synchronization.
12. Runtime state is owned by a model and device. Request state is owned by a
    semantic request. No process-global runtime singleton is allowed.
13. `offload=false` must match Stock from the same upstream commit in behavior
    and remain within the Phase 1 performance gate.
14. SSD is not part of the first working path. It may be added only as an
    `SSD -> DRAM -> GPU` cold tier after the host-DRAM path passes its gates.

## Phase status

| Phase | State | Gate evidence |
| --- | --- | --- |
| 0 - frozen Stock baseline | COMPLETE | Fixed commit/tag; CUDA Stock build 681/681; merged CTest gate 45/45; golden logits; three-run benchmark and deterministic CLI evidence |
| 1 - router activation trace | COMPLETE | Build 684/684; CTest 46/46; trace, golden, and performance gates passed |
| 2 - strict manifest and HostRamStore | COMPLETE | Build 689/689; CTest 47/47; sanitizer, corruption, target repack, golden, and performance gates passed |
| 3 - static GPU slots and page table | COMPLETE | Build 694/694; CTest 49/49; sanitizers, target static-slot golden, and Patched-off gates passed |
| 4 - event-ticket LRU demand load | COMPLETE | Build 699/699; CTest 51/51; sanitizers, bounded target golden with misses/evictions, capacity fault, and Patched-off gates passed |
| 5 - prefill expert waves | COMPLETE | Build 310/310; CTest 51/51; deterministic token-packed waves, sanitizers, 48-slot target golden, and Patched-off gates passed |
| 6 - asynchronous transfer overlap | COMPLETE | Build 699/699; CTest 51/51; event-order and sanitizer gates; target golden; Patched-off parity; Nsight device overlap passed |
| 7 - credible LRU baseline | COMPLETE | Build 699/699; CTest 51/51; sanitizers and golden gates; conserved metrics; same-harness cold/warm Stock, Patched-off, Full-resident-v2, and LRU-demand results |
| 8 - decode-only EAMC eviction | COMPLETE | Build 702/702; CTest 52/52; sanitizers; request lifecycle/math/replacement/victim tests; target prefill isolation and decode accumulation; Patched-off parity |
| 9 - decode-only EAMC prefetch | COMPLETE (DEFAULT OFF) | Build 704/704; CTest 52/52; sanitizers; byte-exact populated-corpus logits; real future H2D/hit/waste accounting; no stable TPOT gain, so promotion gate keeps it disabled |
| 10 - optional SSD cold tier | NOT STARTED | Host DRAM path and Phase 9 gates must pass first |

## Phase 0 record

### Completed checks

- Read the three required project documents to EOF.
- Verified both supplied papers as arXiv:2401.14361v2 and v3.
- Audited the archived v1 code and historical progress claims against source.
- Verified that the supplied latest-source snapshot matches the fixed upstream
  commit at the key integration files.
- Created the v2 worktree with a real upstream clone.
- Created an isolated Docker development container.
- Mounted `/inputs` and `/models` read-only and `/workspace` read-write.
- Pinned the container to one physical NVIDIA L20.
- Located the original and v1-repacked Qwen MoE model files.
- Wrote the initial architecture and integration map before building.

### Verified container identity

- Container name: `llama-moe-v2-dev`
- Container ID: `2653f132afe1434e1fdf367a0b45fe5bd632753ca88d8bf5466293be66413e9b`
- Image ID: `sha256:0fec1dff21d554c02573be65f48ebb302c36fbd4a0b67c7217573b2c2ee1a853`
- Image label: `llama-moe-v2-dev:cuda12.8-phase0`
- Base image ID: `sha256:a33d1602aab3aa7740698f87726dd80bbaba66aee4a797d60137d137d631cfa1`
- CUDA toolkit: 12.8
- GPU UUID: `GPU-76684970-c5fc-f3d7-8a03-cc1f3f58975e`
- GPU PCI address: `00000000:5A:00.0`
- GPU model: NVIDIA L20, 46068 MiB
- Driver: 575.64.03

The derived image adds Git LFS and small development utilities required by the
upstream test suite. It does not copy or build project source.

### Phase 0 gate result

- Captured the full host, container, compiler, CUDA, GPU, filesystem, and model
  identity record in `docs/benchmarks/moe-v2/phase0/`.
- SHA-256 of the original model is
  `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`.
- Configured a Release CUDA build for compute capability 8.9 and built 681/681
  targets. `GGML_NATIVE` is disabled.
- The initial main-label CTest run passed 43/45. Its two preserved failures
  were a missing Git LFS tokenizer fixture and the full backend operation
  matrix reaching 900 seconds.
- The tokenizer test passed unchanged in 6.32 seconds after installing Git LFS.
  The unfiltered backend matrix passed in 1451.44 seconds after raising only
  its timeout to 3600 seconds. The merged Phase 0 test gate is 45/45.
- Saved fixed-prompt final logits and four SHA-256 checksums. The logits binary
  hash is `d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.
- Recorded three warm `llama-bench` samples. pp512 mean/stddev are
  5130.822847/32.335429 tok/s; tg128 mean/stddev are
  157.730140/2.713471 tok/s. Exact samples and variance are in
  `phase0-summary.md` and `stock-bench.json`.
- Recorded three independent fixed-seed greedy CLI runs. Raw stdout differs
  only in the dynamic throughput line. Removing exactly that line produces
  three byte-identical files with SHA-256
  `ddb48576e9b29a71d55f5523edd11c147ad619ce21db68268973ccf2dbfdef92`.
- The first model access is classified as page-cache-unclassified because this
  shared server's host cache was not dropped. Benchmark and CLI runs after the
  model load are classified as warm. No physical-cold result is claimed.
- GPU utilization was 0% in both saved boundary snapshots. The after snapshot
  was recovered about 9 minutes 33 seconds after CLI run 3 because the old
  script exited at its raw-output comparison. It does not establish that the
  GPU was uncontended at every point inside the run.

### Phase 0 changed files and invariants

- `.devops/moe-v2.Dockerfile` defines the pinned development/test additions;
  it does not copy source or model data.
- `scripts/moe-v2/phase0-*.sh` capture the environment, build, tests, reruns,
  Stock model runs, and derived evidence without modifying input directories.
- `docs/architecture.md` fixes ownership and phase semantics.
- `docs/integration-map.md` records upstream scheduler, CPU-MoE, loader,
  direct-I/O, pinned-upload, event, and router extension points.
- `docs/benchmarks/moe-v2/phase0/` contains commands, raw output, checksums,
  deterministic canonical output, GPU snapshots, and the generated summary.

The Phase 0 source is identical to fixed upstream. The original GGUF is the
only model used for Stock. `n_ubatch` remains 512. No v1 patch, EAMC corpus,
SSD path, generic eval callback, or offload runtime is present. The Phase 0 Git
commit is the commit containing this record.

## Phase 1 record

### Completed scope

Phase 1 adds only opt-in router activation telemetry. It exposes exact
per-layer expert token counts from the router's final top-k IDs while leaving
expert placement and computation unchanged.

The Phase 1 gate establishes:

- Telemetry is disabled by default and disabled mode does not allocate trace
  state, add graph outputs, copy router IDs, or change scheduling.
- Every selected top-k ID contributes one count. Repeated selections across
  tokens are counted; the trace is not a deduplicated expert set.
- Prefill and decode records are explicitly distinguished by execution mode.
  Prefill counts never enter a decode request matrix or any EAMC corpus.
- Router data is associated with the owning context/model and concrete
  backend. No process-global singleton or static mutable trace state exists.
- The production trace path does not use the generic graph eval callback and
  does not introduce a backend/device synchronization at each MoE layer.
- Trace output is bounded and written outside the per-layer execution path.
- Unit tests cover exact counts, duplicate IDs, invalid IDs, reset/lifetime,
  and prefill/decode separation.
- The target CUDA model produces a valid `L x E` trace with each observed row
  summing to `n_tokens * top_k`.
- Telemetry-disabled Patched-off matches Phase 0 Stock golden logits and is
  measured with the same pp512/tg128 benchmark contract.

### Phase 1 implementation and evidence

The implementation is context-owned and opt-in. It records the final
`selected_experts` IDs consumed by each MoE layer, retains both a strided
top-k view and its argsort backing tensor as graph outputs, and captures IDs
after graph submission. CUDA uses a per-context host buffer and stride-aware
asynchronous 2D D2H. Non-async backends synchronize once per backend group and
ubatch. Counts are accumulated at normal context synchronization and exported
later as separate prefill and decode `L x E` matrices.

Changed source and test files:

- `include/llama.h`, `src/llama-cparams.h`
- `src/llama-context.{h,cpp}`, `src/llama-graph.{h,cpp}`
- `src/llama-moe-telemetry.{h,cpp}`
- `common/{arg.cpp,common.cpp,common.h}`
- `examples/debug/debug.cpp`, `tools/completion/completion.cpp`
- `tests/test-moe-telemetry.cpp`, `tests/CMakeLists.txt`, `src/CMakeLists.txt`
- `docs/architecture.md`, `docs/integration-map.md`

Gate commands were run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase1-build.sh
scripts/moe-v2/phase1-test.sh
scripts/moe-v2/phase1-run.sh
scripts/moe-v2/phase1-finalize.sh
scripts/moe-v2/phase1-audit.sh
```

The CUDA Release build completed 684/684 targets. The dedicated telemetry test
passed 1/1 and the main CTest label passed 46/46 (including 1424.68 seconds
for `test-backend-ops`; total CTest wall time 1521.25 seconds). The target
Qwen3.6-35B-A3B-UD-Q4_K_M model produced 40 prefill router observations and
280 decode router observations across 40 layers, with 256 experts and top-k 8.
Every row has zero invalid IDs and sums to `tokens_per_layer * 8`; the
prefill/decode token counts are 21 and 7 respectively for this fixed prompt.

Telemetry-disabled Patched-off and telemetry-on logits, text, prompt, and
token artifacts are byte-identical to Phase 0 Stock. The logits SHA-256 is
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.
Patched-off pp512 is 5122.966069 tok/s versus Stock 5130.822847
(-0.153129%); tg128 is 157.727661 tok/s versus 157.730140 (-0.001572%).
Both remain within the 2% regression gate. Exact raw outputs, checksums,
commands, and validation files are in
`docs/benchmarks/moe-v2/phase1/phase1-summary.md` and the files beside it.

Phase 1 intentionally does not add a manifest, HostRamStore, GPU slots,
demand loading, expert waves, transfer overlap, EAMC, prefetch, SSD I/O, or
sidecar persistence. Prefill telemetry remains observation-only. Decode EAM
request lifecycle and all eviction/prefetch behavior remain future phases.

The independent Phase 1 commit is the commit that records this section.

## Phase 2 record

### Completed scope

Phase 2 implements storage correctness only. It adds an offline repack tool,
a strict embedded manifest, and an ordinary-DRAM HostRamStore. It does not
change model tensor placement or execute from the store.

The Phase 2 format and ownership invariants are:

- The source is the original GGUF. Input directories and model files remain
  read-only.
- Every routed expert slice is keyed by `(layer, expert, kind)` and is
  physically copied into its own aligned range. Accepted layouts are either
  `gate + up + down` or `gate_up + down`; incomplete or mixed layers fail.
- The manifest records magic, schema version, endian marker, architecture,
  layer/expert dimensions, source model SHA-256, source tensor identity,
  dtype, full tensor shape/stride, source/store offsets, length, alignment,
  and per-slice SHA-256.
- Header/table sizes, integer ranges, quantization block layout, duplicate
  keys, missing experts, range overlap, alignment, file size, manifest hash,
  model fingerprint, and slice checksums are validated before access.
- HostRamStore owns one exact-size ordinary host allocation. It is an object
  with explicit lifetime, not a process-global singleton, and it never pins
  the full expert store.
- Direct I/O may be used only for the initial bounded file-to-DRAM load through
  the existing llama file abstraction. Phase 2 adds no SSD tier, worker,
  H2D, GPU slot, page table, eviction, prefetch, or EAMC behavior.
- Default inference does not construct or query the store. Patched-off must
  remain functionally and performance equivalent to Phase 0 Stock.

The target gate covers Q4_K, Q5_K, and Q6_K separate expert tensors from
Qwen3.6-35B-A3B, plus a synthetic fused `gate_up + down` layout. Tests must
include exact repack/store/source round-trip and deliberate corruption of
magic, version, endian, fingerprint, alignment, ranges, manifest table,
payload checksum, truncation, missing kind, and inconsistent expert counts.

Completion requires the CUDA Release build, all Phase 2 unit/fault tests, a
real target-model repack and sampled byte-for-byte source comparison, main
CTest, Stock golden parity, the disabled-path performance gate, raw evidence,
and one independent Phase 2 Git commit.

### Phase 2 implementation and evidence

The implementation is standalone and explicit-lifetime. It adds a physically
repacked expert store with an embedded strict manifest, an ordinary-DRAM
HostRamStore, and an offline repack/verification tool. Default model loading
and inference do not construct or query the store.

Changed source and test files:

- `src/llama-moe-store.{h,cpp}`, `src/CMakeLists.txt`
- `tools/moe-repack/{CMakeLists.txt,main.cpp}`, `tools/CMakeLists.txt`
- `tests/test-moe-store.cpp`, `tests/CMakeLists.txt`
- `docs/architecture.md`, `docs/integration-map.md`

Gate commands were run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase2-build.sh
scripts/moe-v2/phase2-test.sh
scripts/moe-v2/phase2-sanitize.sh
scripts/moe-v2/phase2-repack.sh
scripts/moe-v2/phase2-run.sh
scripts/moe-v2/phase2-finalize.sh
scripts/moe-v2/phase2-audit.sh
```

The CUDA Release build completed 689/689 targets. The dedicated Phase 1/2
tests passed 2/2; the final zero-layer fault-test rebuild and rerun passed 1/1;
ASan+UBSan passed 1/1; and the main CTest label passed 47/47. The real target
repack produced 30,720 independently aligned slices in a 19,578,359,808-byte
store. Its SHA-256 is
`7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0`.
All 256 deterministic source byte comparisons passed in both buffered repack
and direct-I/O verification.

Patched-off logits, text, prompt, and tokens are byte-identical to Phase 0
Stock. The logits SHA-256 remains
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.
Patched-off pp512 is 5131.879858 tok/s versus Stock 5130.822847
(+0.020601%); tg128 is 158.090912 tok/s versus 157.730140 (+0.228727%).
Both pass the 2% disabled-path regression gate.

Exact commands, raw outputs, checksums, fault tests, and derived results are in
`docs/benchmarks/moe-v2/phase2/phase2-summary.md` and the files beside it.
Phase 2 intentionally makes no claim about GPU slots, runtime H2D, demand
loading, eviction, expert waves, overlap, EAMC, prefetch, or SSD behavior.
Those remain blocked by their later phase gates.

The independent Phase 2 commit is the commit that records this section.

## Phase 3 record

### Completed scope

Phase 3 establishes static GPU slot correctness only. A fixed expert resident
set is selected before model execution, populated once during model loading,
and never changed while a context is running. There is no runtime demand I/O,
eviction, admission policy, transfer worker, prefetch, or EAMC behavior.

The Phase 3 design invariants are:

- The optional runtime is owned by one model and concrete device. No mapping,
  tensor, or lifecycle state is process-global.
- One logical expert group maps to one physical slot containing all required
  gate/up/down payloads. A partially populated group is never compute-visible.
- The page table maps every logical expert ID either to one valid physical slot
  or to `ABSENT`. Duplicate slots and out-of-range IDs fail validation.
- Router IDs remain exact upstream top-k logical IDs. A dedicated graph
  operation remaps them before every slot-backed `MUL_MAT_ID`/`ADD_ID` use.
- An `ABSENT` lookup fails explicitly. It never aliases slot zero or silently
  produces zero weights.
- HostRamStore reads and H2D copies occur only during model initialization.
  Once loading completes, inference performs no store read or slot mutation.
- Phase 3 does not use the generic eval callback, alter `n_ubatch`, add a
  per-layer backend/device synchronization, or enter the Phase 4 scheduler
  demand-copy path.
- `offload=false` remains the default and does not allocate slots, a page
  table, HostRamStore, events, workers, or runtime metrics.

The first target remains Qwen3.6-35B-A3B-UD-Q4_K_M on one CUDA device. The
gate requires page-table and slot-layout unit tests, a CUDA slot-kernel test,
compute-sanitizer coverage, target-model static-slot golden logits against the
same-commit full-resident path, Patched-off Stock parity/performance, complete
raw evidence, and one independent Phase 3 commit.

### Phase 3 implementation and evidence

The implementation adds a typed `moe_static_slots_path` model option and a
model-owned `llama_moe_static_runtime`. With the option disabled, model tensor
placement and graph construction remain the normal upstream path. With it
enabled for the target, original routed expert tensors stay CPU-mapped while a
strict HostRamStore is validated and uploaded once into independently allocated
GPU slot tensors. The runtime publishes complete groups and per-layer I32 page
tables only after initialization.

The exact upstream logical top-k IDs remain authoritative for telemetry and
routing weights. Static execution makes those IDs contiguous, performs a GPU
page-table `GET_ROWS`, reshapes the physical IDs, and supplies them to the
existing `MUL_MAT_ID` expert kernels. The production Phase 3 table is a full
identity mapping; the CUDA unit test uses a non-identity mapping to prove that
slot order and logical order are independent.

Changed source and test files:

- `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}`
- `src/llama-model.{h,cpp}`, `src/llama-model-loader.{h,cpp}`
- `src/llama-moe-static.{h,cpp}`, `src/llama-moe-store.{h,cpp}`
- `src/llama-graph.{h,cpp}`, `src/models/qwen35moe.cpp`
- `tests/test-moe-static.cpp`, `tests/test-moe-static-slots.cpp`
- `docs/architecture.md`, `docs/integration-map.md`

Gate commands were run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase3-build.sh
scripts/moe-v2/phase3-test.sh
scripts/moe-v2/phase3-sanitize.sh
scripts/moe-v2/phase3-compute-sanitize.sh
scripts/moe-v2/phase3-run.sh
scripts/moe-v2/phase3-finalize.sh
scripts/moe-v2/phase3-audit.sh
```

The fresh CUDA Release build completed 694/694 targets. Dedicated MoE tests
passed 4/4; ASan+UBSan passed 2/2; the main CTest label passed 49/49; and
NVIDIA Compute Sanitizer reported zero errors and zero leaked bytes. Its
non-identity CUDA page-table/kernel comparison remapped six IDs with zero
absolute output error.

On Qwen3.6-35B-A3B-UD-Q4_K_M, static mode retained a 20,699.72 MiB CPU-mapped
model buffer and a 1,921.34 MiB non-expert CUDA model buffer, then allocated an
18,662.04 MiB static slot buffer backed by the validated 18,671.38 MiB host
store. It created 40 page tables with 256 slots each. The effective
`n_ubatch=512` was unchanged.

Stock, same-commit full-resident, and static-slot logits, text, prompt, and
tokens are byte-identical. The logits SHA-256 remains
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.
Patched-off pp512 is 5139.201883 tok/s versus Stock 5130.822847 (+0.163308%);
tg128 is 157.613596 tok/s versus 157.730140 (-0.073888%). Both pass the 2%
disabled-path regression gate.

Exact commands, raw output, checksums, sanitizer logs, and derived results are
in `docs/benchmarks/moe-v2/phase3/phase3-summary.md` and the files beside it.
This phase does not claim bounded-memory execution: its all-expert slots require
about 18.7 GiB of expert VRAM and therefore do not fit a 10 GB GPU. It also
does not implement runtime demand loading, mutation, eviction, waves, transfer
overlap, EAMC, prefetch, or SSD. Those remain behind later phase gates.

The independent Phase 3 commit is the commit containing this section.

## Phase 4 record

### Completed scope and invariants

Phase 4 starts from commit
`2f42c57275459233debeb386b281b52f43078529`. It adds bounded, per-layer GPU
slots and correctness-first LRU demand loading from the Phase 2 HostRamStore.
It does not add prefill waves, transfer/compute overlap, EAMC, predictive
prefetch, or SSD.

The implementation preserves these invariants:

- A dedicated scheduler boundary occurs immediately before the GPU page-table
  lookup. It is not implemented with the generic eval callback.
- The router segment produces exact logical top-k IDs. Only their compact I32
  view is copied to bounded pinned host staging, and completion is waited with
  a backend event rather than a backend/device-wide synchronize.
- One slot contains a complete gate/up/down expert group. H2D is enqueued before
  the corresponding logical-to-physical mapping becomes compute-visible.
- Every slot reuse increments a generation. Completion and release accept only
  matching event tickets; stale tickets cannot publish or release a reused
  slot.
- A slot referenced by the current expert segment is not evictable. Among
  eligible resident slots, demand replacement is deterministic LRU.
- Runtime, cache, events, staging, page tables, and metrics are owned by one
  model and concrete device. There is no process-global runtime singleton.
- Phase 4 supports a router working set only when its unique active experts fit
  the configured slots for that layer. A larger prefill working set fails
  explicitly; Phase 5 will add expert waves.
- The configured `n_ubatch` is never reduced to satisfy slot capacity.
- Host DRAM remains the only backing store. Runtime inference performs no SSD
  read and does not label current-layer demand loading as prefetch.
- The option-disabled path does not install the dedicated scheduler callback,
  allocate cache/event/staging state, or change graph splits.

The gate requires deterministic cache/eviction/ticket/fault tests, a dedicated
scheduler-boundary test, CUDA sanitizer coverage, target-model golden logits
under bounded slots with real misses and evictions, a proof that no per-layer
backend/device synchronize was added, unchanged effective `n_ubatch`, and the
same Stock/Patched-off functional and performance comparison used by earlier
phases. Completion will be recorded only after raw evidence and an independent
Phase 4 commit exist.

### Phase 4 implementation and evidence

Phase 4 adds a model-owned `llama_moe_demand_runtime`, bounded complete expert
groups, per-layer deterministic LRU state, generation/refcount tickets,
bounded pinned router/page-table staging, device events, metrics, and typed
model/CLI configuration. A dedicated scheduler callback forces a semantic
split immediately before each page-table `GET_ROWS`; the generic eval callback
is not used.

The callback waits only for a router event after compact I32 D2H. It enqueues
complete HostRamStore expert slices and the corresponding page table on the
same concrete CUDA backend stream, then the scheduler submits the expert
segment. It adds no backend/device-wide synchronization. The target requires
router and expert work to use the same backend instance; cross-stream transfer
dependencies remain Phase 6.

The exact top-k view and its argsort backing are retained across the split.
This was required for correctness: a diagnostic 256-slot run proved payload,
page-table, and mapped-ID bytes were correct but still changed logits until the
router backing lifetime was protected. With the fix, full-capacity and bounded
LRU demand modes reproduce Stock exactly.

Changed source and test files:

- `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}`
- `ggml/include/{ggml.h,ggml-backend.h}`, `ggml/src/ggml-backend.cpp`
- `src/llama-context.cpp`, `src/llama-graph.cpp`
- `src/llama-model.{h,cpp}`, `src/llama-moe-demand.{h,cpp}`
- `tests/test-moe-demand.cpp`, `tests/test-moe-scheduler.cpp`
- `tests/test-moe-static-slots.cpp`, `tests/CMakeLists.txt`
- `docs/architecture.md`, `docs/integration-map.md`

The fresh CUDA Release build completed 699/699 targets. Dedicated MoE tests
passed 6/6; ASan+UBSan passed 4/4; and the final main-label regression passed
51/51 in 1519.12 seconds, including the unchanged full backend operation
matrix in 1404.27 seconds. NVIDIA Compute Sanitizer reported zero errors and
zero leaked bytes for the dedicated CPU/CUDA scheduler test and F32, Q4_K,
Q5_K, and Q6_K non-identity slot mappings. Every mapping comparison had zero
absolute output error.

On Qwen3.6-35B-A3B-UD-Q4_K_M, 112 slots per layer allocate 8164.66 MiB of
expert GPU slots, retain `n_ubatch=512`, and produce 42 graph splits. Across
warmup plus the fixed 21-token prompt, the runtime observed 80 boundaries,
200 hits, 3270 misses, 12 evictions, 6,248,759,296 expert H2D bytes, 80
transfer tickets, zero capacity failures, and zero stale tickets. Stock,
Patched-off, and Demand-LRU logits/text/prompt/tokens are byte-identical; the
logits SHA-256 is
`d23bae4c233072dd1607ffd6227c13a702377f4c1f48631068d40c66eb237aff`.

An eight-slot target fault run exits nonzero with the required explicit
capacity error and does not reduce `n_ubatch`. Patched-off retains two graph
splits and passes the performance gate: pp512 is 5133.940543 tok/s
(+0.060764% versus Stock) and tg128 is 157.553899 tok/s (-0.111736%).

The bounded demand prompt rate is 11.85 tok/s. This is recorded as a Phase 4
correctness result, not a credible LRU performance baseline or overlap result.
The first store access is page-cache-unclassified because the shared server's
OS cache was not dropped; later access is warm. Exact commands, complete raw
output, checksums, failed-attempt provenance, and derived gates are in
`docs/benchmarks/moe-v2/phase4/phase4-summary.md` and adjacent files.

Phase 4 implements no waves, H2D/compute overlap, EAMC, predictive prefetch, or
SSD tier. Phase 5 was still NOT STARTED at the Phase 4 gate. The independent
Phase 4 commit is the commit containing this record.

## Phase 5 record

### Scope and invariants

Phase 5 starts from commit
`7d7da49f905a5b64481d7ec25448bc60573d16ee`. It adds correct prefill expert
waves when one router working set exceeds the configured slots per bank. It
does not add EAMC, predictive prefetch, SSD, or a claim of transfer/compute
overlap.

The implementation preserves these invariants:

- The exact upstream router top-k IDs and normalized weights remain
  authoritative. Wave planning must not reroute, renormalize, or deduplicate
  token contributions.
- Active logical experts are deterministically grouped into slot-sized waves.
  Every selected `(token, top-k position)` route contributes in exactly one
  wave.
- Each wave uses a page table plus an explicit presence mask. Inactive routes
  may use a safe physical ID for shape stability but must contribute exact
  zero before route aggregation.
- Per-route wave contributions are accumulated before the existing ordered
  route scatter-add, preserving the original aggregation order.
- Two model/device-owned slot banks alternate by wave. Phase 5 proves the
  double-buffer ownership and dependency structure; Phase 6 must still prove
  real next-wave H2D/current-wave compute overlap.
- Decode with batch 1 remains one wave because its top-k fits the minimum slot
  capacity. Phase 5 introduces no decode EAMC behavior.
- Prefill performs no EAMC query, eviction, corpus update, predictive prefetch,
  or synchronous sidecar persistence.
- Slot pressure never changes the configured `n_ubatch` and never splits the
  user micro-batch into one-token calls.
- Wave transitions use dedicated scheduler boundaries and backend events, not
  the generic eval callback or backend/device-wide synchronization.
- Disabled mode does not allocate wave state, add wave graph nodes, install a
  callback, or change Stock graph splits/performance.

The gate requires deterministic planner/mask tests, CPU and CUDA multi-wave
scheduler tests, generation/refcount/fault coverage, sanitizer coverage, and a
target-model golden run where active experts exceed slots and at least two
non-empty waves execute. It must record effective `n_ubatch`, wave counts,
slot-bank bytes, H2D bytes, misses/evictions, and Patched-off Stock parity.
### Implemented path

Phase 5 keeps the upstream top-k IDs and normalized weights authoritative. It
partitions first-seen active experts into deterministic slot-sized waves, then
packs only tokens with a route in the current wave while preserving the
original top-k dimension. Each packed row has distinct physical IDs: active
routes map to resident slots and inactive routes map to distinct safe slots
with an exact-zero presence weight. The output is scattered to the original
`(token, top-k position)` route and aggregated in upstream top-k order.

Two complete slot banks are model/device owned and alternate by wave. A
single-wave graph takes the Phase 4 direct page-table path. Multi-wave control
tensors are graph-local output-retained leaves, not application inputs; this
ensures the dedicated scheduler callback and expert split use the same backend
allocation. An earlier input-copy version published to a different scheduler
copy and produced zero wave-weight sums. The target diagnostic now proves that
the four layer-0 graph waves sum to `21.000000` for the 21-token prompt.

Phase 5 deliberately keeps transfer and compute serialized. Small route maps
are synchronously published for correctness, and no overlap ratio is claimed.
Phase 6 must replace this with an explicit transfer-backend/event dependency.

### Gate results

- CUDA Release build completed 310 generated build steps after the dedicated
  Phase 5 configure; MoE tests passed 6/6.
- Main-label CTest passed 51/51 in 1581.00 seconds. The unchanged exhaustive
  `test-backend-ops` accounted for 1500.47 seconds.
- ASan+UBSan passed 4/4. Compute Sanitizer reported zero errors and zero leaked
  bytes for the scheduler and F32/Q4_K/Q5_K/Q6_K wave tests.
- The target used 48 slots per bank, two banks, 6998.41 MiB of expert slot
  storage, and retained `n_ubatch=512`.
- The 21-token target executed 123 non-empty and 77 empty graph waves across
  prefill plus the debug decode call; maximum actual waves per layer was 3.
  It transferred 6,401,081,344 expert bytes with zero capacity failures and
  zero stale tickets.
- Patched-off remained within the 2% gate: pp512 was 5133.108416 tok/s
  (`+0.044546%` vs Stock) and tg128 was 157.772355 tok/s (`+0.026764%`).
- Prompt bytes and token IDs are exact, and top-1 logit ID is 271 in both
  Patched-off and wave runs. Quantized remap/wave ordering produces bounded
  numerical differences: max absolute 0.383041263, mean absolute 0.0578490774,
  RMSE 0.0732805576. The gate limits are 0.5, 0.1, and 0.12 respectively.
- The target prompt evaluation was 11.58 tok/s. This is correctness evidence,
  not the credible LRU performance baseline required in Phase 7.

Complete commands and raw output are under
`docs/benchmarks/moe-v2/phase5/`. Phase 5 adds no EAMC, predictive prefetch,
SSD tier, generic eval callback page faults, `n_ubatch` reduction, or
backend/device-wide synchronization.

## Phase 6 record

### Scope and invariants

Phase 6 starts from commit
`1b58c6d5aa8ea1e498b5376309b82b3460d5187a`. It is limited to real
host-to-device transfer and expert-compute overlap for the Phase 5 double
buffer. It does not add EAMC, predictive prefetch, SSD, or a Phase 7
performance claim.

The implementation must preserve these invariants:

- Expert and route-control H2D uses a model/device-owned transfer backend
  distinct from the scheduler compute backend.
- Each bank has an explicit transfer-ready event. The compute stream waits on
  only the event for the bank it is about to consume.
- Each submitted expert split records a compute-done event for its bank. The
  transfer stream waits on that event before overwriting the bank on reuse.
- HostRamStore remains ordinary DRAM. A bounded per-bank pinned staging area
  owns every asynchronous H2D source until its transfer-ready event completes.
- Event tickets carry bank generations; stale, duplicated, missing, or
  out-of-order completion cannot publish or reuse a bank.
- The router D2H dependency may block the host once per layer boundary, but
  wave transitions add no backend/device-wide synchronization.
- Prefill continues to use exact router top-k, grouping, waves, and
  gather/compute/scatter only. It performs no EAMC query, eviction, corpus
  update, predictive prefetch, or sidecar write.
- Slot pressure never changes `n_ubatch`. Disabled mode creates no transfer
  backend, pinned staging, events, callbacks, or graph splits and must retain
  Stock behavior and performance.

The gate requires deterministic event-order, stale-generation, transfer-fault,
and bank-reuse tests; CPU/CUDA scheduler coverage; sanitizers; target-model
golden logits; unchanged effective `n_ubatch`; Patched-off Stock parity; and a
real GPU timeline showing next-wave H2D concurrent with current-wave expert
compute. Enqueue timestamps alone are not accepted as overlap evidence.

### Implemented path

- A second backend instance owned by the model/device provides a CUDA transfer
  stream. `offload=false` does not construct that backend or the demand runtime.
- Each of the two 48-slot banks owns transfer-ready and compute-done events.
  Compute waits only for its selected bank; transfer waits only before reusing
  a bank whose previous compute was submitted.
- Per-bank pinned staging keeps asynchronous expert H2D sources alive while
  HostRamStore remains ordinary DRAM.
- Transfer tickets enforce
  `transfer_pending -> transfer_ready -> compute_queued` with bank generations.
- Route controls are published on the transfer stream. The host waits for the
  router D2H event only on wave zero rather than synchronizing every wave.
- After exact router results are available, the current wave callback may
  enqueue the exact next wave's expert H2D into the other bank. This is
  deterministic intra-layer wave lookahead, not EAMC, a predicted expert set,
  or a multi-layer predictive-prefetch queue.

### Completed gates

- Fresh CUDA Release build: `699/699` targets.
- Dedicated MoE tests: `6/6`; complete main regression: `51/51` in
  `1494.21 s`.
- ASan/UBSan tests: `4/4`. Compute Sanitizer reported zero errors and zero
  leaked bytes for the CUDA scheduler and static-slot tests.
- Target: `Qwen3.6-35B-A3B-UD-Q4_K_M`, two 48-slot banks, effective
  `n_ubatch=512`. There were 200 wave boundaries, 200 transfer waits, 200
  compute tickets, and 198 safe bank reuses after compute-done waits. Capacity,
  stale-ticket, transfer, and compute-abort failure counts were all zero.
- Exact next-wave lookahead scheduled 43 waves and `1,785,782,272` expert H2D
  bytes. Total expert H2D was `6,401,081,344` bytes; bounded pinned staging was
  `189,136,896` bytes.
- Target versus Patched-off output kept the exact prompt and token sequence,
  the same top-1 token ID 271, and passed numeric thresholds with max absolute
  error `0.383041263`, mean absolute error `0.0578490774`, and RMSE
  `0.0732805576`.
- Patched-off measured `5127.557852 tok/s` for pp512 and `157.505353 tok/s`
  for tg128, respectively `-0.063635%` and `-0.142514%` versus Phase 0 Stock;
  both pass the 2% gate.
- The formal 482-token Nsight trace found 23,342 expert H2D intervals on the
  transfer stream, `14,597,111,152` H2D bytes, `758,443,803 ns` of H2D device
  time, and `21,566,867 ns` overlapping CUDA kernels. The device-timestamp
  overlap ratio is `0.028435682` (2.8436%), above the 1% Phase 6 gate.

The target correctness run reported `7.44 tok/s`; it is deliberately not used
as a Phase 7 performance result. Complete commands, raw outputs, hashes, and
the derived gate files are under `docs/benchmarks/moe-v2/phase6/`. At the
Phase 6 commit, Phase 7 had not started.

## Phase 7 record

### Scope and invariants

Phase 7 starts from commit
`4b9ecae16e0f50d4878ffaf9f995cd4408e82fe5`. It is limited to a credible,
reproducible HostRamStore LRU performance baseline. It does not add or consult
EAM/EAMC, create predictive prefetch tasks, or add an SSD tier.

The implementation and harness must preserve these invariants:

- Stock, Patched-off, Full-resident-v2, and LRU-demand use the same model hash,
  prompt corpus, seed, context, `n_batch`, effective `n_ubatch`, threads,
  sampling policy, and physical GPU.
- Full-resident-v2 uses the same v2 executable and slot integration with a
  capacity proven sufficient for the measured working set. It is not silently
  substituted with a different model, CPU-MoE path, or Stock result.
- Cache hits plus misses must equal admitted required experts; miss bytes,
  total expert H2D bytes, lookahead bytes, evictions, and safe bank reuse must
  satisfy explicit conservation checks.
- Request timing reports TTFT, prefill throughput, and per-token decode TPOT
  P50/P95. Profiling-off benchmark runs perform no per-token file output.
- Cold means an explicitly controlled runtime cache state. OS page-cache state
  is reported separately; a run is never called physical-cold unless the host
  cache was verifiably dropped without disturbing other users.
- Warm measurements have an explicit warmup and multiple measured repeats;
  first-run data is not mixed into their median or P95.
- Device overlap remains the Phase 6 event/timestamp measurement. Phase 7's
  `demand_stall_us` is explicitly limited to host-visible waits before pinned
  staging reuse; it is not reported as complete device-side compute stall.
  Per-layer backend/device-wide synchronize count remains zero.
- Slot pressure never changes `n_ubatch`; prefill remains exact router-driven
  waves and does not invoke EAMC.
- `offload=false` remains within 2% of Phase 0 Stock. Phase 7 performance
  evidence is not used to weaken any Phase 0-6 correctness gate.

### Implementation and measurement

- `llama-bench` accepts the static-slot and demand-slot options, so all four
  modes use one benchmark executable, prompt corpus, batching policy, and JSON
  output path.
- A full-resident identity fast path retains the validated static runtime but
  avoids a redundant identity page-table lookup in each expert graph.
- Demand metrics now conserve required experts, hits, misses, evictions,
  expert H2D bytes, lookahead bytes, transfer tickets, and bank reuse.
- Cold means a newly constructed runtime with empty LRU state. The shared host
  OS page cache could not be dropped safely and is labeled
  `uncontrolled-shared-host` in every result. These are not physical-cold
  storage measurements.
- Warm measurements use an explicit warmup plus five measured samples. The
  single cold sample is kept separate and is not included in warm statistics.

### Gate result

- Fresh CUDA Release build: 699/699.
- Dedicated MoE tests: 6/6; complete regression: 51/51 in 1453.48 seconds.
- ASan/UBSan: 4/4; Compute Sanitizer: zero errors and zero leaked bytes.
- Full-resident-v2 golden logits are byte exact. LRU-demand numeric deltas are
  max 0.383041263, mean 0.0578490774, RMSE 0.0732805576.
- Effective `n_ubatch` is 512 in every measured mode.
- Warm Stock is 5121.157 pp512 and 159.036 tg128. Patched-off is 5119.260 and
  159.040; Full-resident-v2 is 5122.479 and 158.898. Both parity gates pass.
- Warm LRU-demand is 86.897 pp512 and 43.362 tg128. Cold LRU-demand is 58.619
  pp512 and 37.249 tg128. These results establish the baseline and show that
  demand loading remains substantially slower than full residence.
- The cold LRU run conserved 47,426 required experts, 33,153 hits, 14,273
  misses, 10,433 evictions, and 27,249,156,096 expert H2D bytes. The warm
  aggregate conserved 243,588 required experts, 171,034 hits, 72,554 misses,
  68,714 evictions, and 138,604,126,208 expert H2D bytes.
- Host-visible staging/reuse waits were 1,082,545 us cold and 8,383,621 us for
  the aggregate warm workload. These counters do not include all device-side
  waiting and are not used as an overlap ratio.

The full commands, raw JSON, stderr metrics, hashes, sanitizer output, and
derived gates are in `docs/benchmarks/moe-v2/phase7/`. The forbidden-path
audit is empty. All Phase 7 gates pass, so Phase 8 may begin.

## Phase 8 record

### Scope and invariants

Phase 8 starts from commit
`8481dbb37d087eab3da5967482f6c7a247115ebd`. It adds decode-only EAMC-assisted
victim selection after all Phase 0-7 gates passed.

- One explicit semantic request owns one `L x E` decode token-count matrix
  across every decode call. Prefill chunks never contribute to that matrix.
- The initial implementation accepts batch-1 decode only and rejects an EAMC
  decode observation with more than one token.
- The partial current request is compared with historical complete decode
  request matrices. Multiple neighbors are aggregated and each comparable row
  is normalized exactly once.
- Layer proximity is applied exactly once when EAMC scores are combined with
  the current layer's eviction choice.
- A full corpus replaces its history entry most similar to the completed new
  request. It never uses FIFO replacement.
- Prefill performs telemetry only: zero EAMC queries, corpus appends,
  EAMC-driven evictions, prefetch tasks, and sidecar writes.
- Phase 8 changes victim selection only. It contains no predictive prefetch
  queue or task; that remains Phase 9.
- Corpus/runtime state is model-device owned; active request state is context
  owned. No process-global singleton or synchronous hot-path sidecar write is
  permitted.

The gate requires lifecycle, accumulation, cosine matching, multi-neighbor
aggregation, row normalization, most-similar replacement, phase isolation,
batch rejection, victim-selection, and explicit no-prefetch tests, plus fresh
build, regression, sanitizer, target golden, and Patched-off parity evidence.

### Implementation

- `llama_moe_eamc_corpus` is owned by the loaded model and protected by its own
  mutex. It has fixed matrix dimensions, entry capacity, neighbor count, and at
  most one active semantic request for the initial supported topology.
- `llama_moe_eamc_request` is context owned. Explicit begin/end/cancel APIs
  preserve one decode `L x E` count matrix across all calls; only end inserts a
  complete nonempty decode matrix into the in-memory corpus.
- The dedicated MoE scheduler callback is context bound and passes request
  state to the model-owned demand runtime only for an explicitly resolved
  batch-1 decode call. Prefill passes a null request pointer before reaching
  the runtime and therefore performs no EAMC operation.
- A query computes cosine similarity between observed rows of the partial
  current request and the same rows of complete historical requests. It keeps
  positive-similarity neighbors, aggregates them once, normalizes each matrix
  row once, then applies layer proximity once when extracting victim priority.
- The LRU planner accepts an optional per-expert priority vector. It still
  protects active/referenced slots and changes only which otherwise evictable
  resident is selected. Empty priority retains the exact Phase 7 LRU order.
- At full capacity, insertion replaces the historical matrix with maximum
  cosine similarity to the new complete request. Request ID breaks an exact
  similarity tie deterministically; arrival order is not the replacement
  policy.
- No sidecar path, persistence call, predictive task, or prefetch queue exists
  in Phase 8. `prefetch_tasks` and `sidecar_writes` are explicit zero metrics.

### Gate result

- Fresh CUDA Release build: 702/702.
- Dedicated MoE tests: 7/7; complete main regression: 52/52 in 1487.40 seconds.
- ASan/UBSan: 5/5. Compute Sanitizer: zero errors and zero leaked bytes.
- Unit/fault tests cover request begin/end/cancel, cross-context active-request
  rejection, multi-call token-count accumulation, prefill isolation, batch>1
  decode rejection, masked cosine, positive-neighbor aggregation, zero-similarity
  rejection, per-row normalization, single layer-proximity application,
  most-similar replacement, EAMC victim choice, and no-prefetch metrics.
- On the target model, EAMC-prefill and LRU-demand logits are byte exact. Both
  have max/mean/RMSE delta 0.383041263/0.0578490774/0.0732805576 versus
  Patched-off, within the established thresholds.
- The target prefill log reports zero EAMC observations, queries, appends,
  victim selections, prefetch tasks, and sidecar writes.
- A three-token completion produces two batch-1 decode calls over 40 MoE
  layers: 80 observations and 80 queries accumulate into exactly one corpus
  append at semantic request end. The first request has no historical neighbor,
  so aggregation and EAMC victim counters correctly remain zero; deterministic
  unit integration covers the populated-corpus victim path.
- Patched-off is 5132.962 pp512 and 158.585 tg128, +0.231% and -0.284% versus
  the same-commit Stock reference. The 2% disabled-path gate passes.
- The final forbidden-path audit reports no generic eval callback, `n_ubatch`
  assignment, per-layer full synchronization, SSD/fread path, predictive
  prefetch construction, or process-global runtime.

All commands, raw logs/JSON, logits, hashes, sanitizer output, source diff, and
derived gates are in `docs/benchmarks/moe-v2/phase8/`. The initial corpus is
memory-only and the completion integration intentionally rejects interactive
multi-turn mode because request boundaries there are not yet explicit. Phase 9
may begin; no Phase 9 code is included in this commit.

## Phase 9 record

### Scope and invariants

Phase 9 starts from commit
`81282b3f08d51a7ed5679ab43491adb96c8893ca`. It extends the decode-only EAMC
path with bounded future-layer predictive prefetch after all Phase 0-8 gates
passed.

- Prefill remains telemetry-only and creates, submits, or consumes no EAMC
  prediction or prefetch task.
- Only an explicit batch-1 decode request may query the EAMC corpus and create
  future-layer tasks.
- One neighbor search produces one pEAM. Neighbor aggregation and row
  normalization occur once per prediction, and layer proximity is applied
  exactly once when task priority is produced.
- A prefetch task names a future layer and logical expert and must cause a real
  host-DRAM-to-GPU transfer before that layer's demand boundary. Current-layer
  victim scoring alone is not prefetch.
- Demand has strict priority over speculative work. Queued stale tasks are
  canceled before submission; already submitted stale work is never used
  without a generation check and is counted as wasted.
- Duplicate tasks are coalesced by request epoch, layer, and expert. Queue and
  staging memory are bounded.
- Speculative cache admission does not pin slots or create compute references.
  Demand may turn a completed prefetched resident into a normal cache hit.
- Transfers use event tickets and never require a layer-wide backend or device
  synchronization. Host DRAM remains the only backing store.
- The runtime remains model/device scoped, request epochs are context scoped,
  and no sidecar write occurs on the token hot path.
- Disabled EAMC and disabled offload paths must preserve the Phase 8 and Stock
  behavior and performance gates.

The gate requires pure scheduler tests for ordering, coalescing, cancellation,
generation rejection, accounting, and prefill isolation; cache-admission and
fault-injection tests; fresh CUDA build and regression; sanitizer checks;
target golden logits; a populated-corpus decode workflow proving real future
H2D and prefetch hits; EAMC-only versus EAMC+prefetch measurements; and a
forbidden-path audit.

### Implementation

- `llama_moe_prefetch_queue` is bounded and model owned. Demand ranks above
  speculative work; future tasks then rank by the pEAM probability with layer
  proximity applied once. Duplicate `(epoch, layer, expert)` tasks coalesce,
  lower-priority work is replaced at capacity, and stale/superseded generations
  are canceled before submission.
- One EAMC query returns current victim priorities and future-layer candidates.
  It performs one neighbor aggregation, one normalization pass per row, and
  one matrix-wide layer-proximity conversion. It does not repeat corpus search
  for queue construction.
- The demand runtime submits exact current work first, then at most one future
  expert group from HostRamStore through a dedicated reusable pinned buffer on
  the transfer backend. A task event and cache generation ticket protect the
  copy. Already submitted work is completed and accounted, never described as
  cancelable.
- Speculative admission creates no compute reference or pin. Demand can consume
  a completed prediction as an ordinary resident hit. Incorrect predictions
  remain legal evictable residents and their task bytes are counted as wasted.
- Request end/cancel and context destruction cancel queued work by request
  epoch at a safe point. Prefill passes a null EAMC request and cannot touch
  the queue or prediction registry.
- Metrics separate prediction candidates/true positives/actual experts from
  queue work, transfer submissions, hits, lateness, and useful/wasted bytes.

### Gate result

- Fresh CUDA Release build: 704/704 with no compiler warnings.
- Dedicated MoE tests: 7/7; complete main regression: 52/52 in 1685.49 seconds.
- ASan/UBSan: 5/5. Compute Sanitizer: zero errors and zero leaked bytes.
- Unit/fault tests cover priority ordering, bounded replacement, demand rank,
  duplicate coalescing, stale epoch/layer and superseded-generation
  cancellation, invalid tasks, non-pinning admission, prefetch-hit transition,
  cancel, and stale generation rejection.
- Target prefill reports zero EAMC observations, queries, appends, task/queue
  work, predictive H2D, and sidecar writes. Its logits are byte exact with LRU.
- A target empty-corpus decode performs 40 observations and one request append
  but zero predictive work.
- The populated-corpus harness executes two 16-token requests across 40 MoE
  layers. EAMC-only and EAMC+prefetch token streams and final logits are byte
  exact. Two complete request EAMs are appended, never one per decode call.
- Phase 9 produces 19200 future-layer tasks, submits five real H2D transfers,
  and completes all five. One is useful: 1900544 useful plus 7602176 wasted
  bytes equals 9502720 predictive H2D bytes.
- Prediction-set precision/recall are both 48.117%; submitted-transfer
  precision is 20.000%; queue and in-flight peaks are 32 and 1.
- Patched-off is 5120.657 pp512 and 157.926 tg128, -0.010% and -0.698% versus
  the same-commit Stock reference. The disabled-path 2% gate passes.
- EAMC+prefetch lowers the measured host-visible demand stall by 5.257%, but
  regresses TTFT by 21.920% and TPOT P50/P95 by 5.128%/14.786% versus EAMC-only.
  The performance-promotion gate therefore keeps prefetch disabled by default.
- The final forbidden-path audit finds no generic eval callback, `n_ubatch=1`,
  backend/device-wide synchronization, SSD/fread path, or mutable process-global
  runtime.

All commands, raw logs/JSON, logits, hashes, sanitizer output, source diff, and
derived gates are in `docs/benchmarks/moe-v2/phase9/`. Phase 9 implementation
and measurement are complete, but it is not promoted as the default policy.
Phase 10 remains not started.

## Design corrections applied to the source documents

The source execution recommendation allowed a separate prefill EAMC. The user
requirement is stricter and has higher priority: the first production version
does not create, query, update, evict from, or persist any prefill EAMC corpus.
Prefill activation counts are telemetry only.

Phase 8 and Phase 9 therefore mean decode-only EAMC. Their negative gate will
require all of these prefill counters to remain zero:

- EAMC neighbor queries
- EAMC-driven evictions
- EAMC prefetch tasks
- EAMC corpus appends
- synchronous EAMC sidecar writes

## Post-Phase 9 formal s32 evaluation

Status: IN PROGRESS.

This evaluation does not change the Phase 9 runtime policy. It adds a
reproducible, configurable, same-process request harness for the bounded-memory
comparison requested by the user:

- Model: `Qwen3.6-35B-A3B-UD-Q4_K_M`.
- Modes: LRU-demand, decode EAMC-only, and decode EAMC+prefetch.
- Capacity: 32 expert slots per layer per bank, with a 10 GiB process peak
  gate and a 9 GiB preferred stability ceiling.
- Corpus: eight semantic categories, twelve requests per category. The first
  eight requests per category form a 64-request history stage; the remaining
  four form a 32-request measured stage.
- Each request presents exactly 1024 model input tokens and performs 256
  batch-1 decode steps. Context is 2048, `n_batch=2048`, and
  `n_ubatch=512`; slot pressure must not alter the requested micro-batch.
- Greedy sampling is deterministic and records seed 42. Each mode runs three
  independent repetitions, recreating model, context, LRU state, and EAMC
  corpus for every repetition.
- Prefill remains outside EAMC in both enabled modes. The same prompt stream,
  order, and output-length contract is used in all three modes.
- Result directories use their actual `Asia/Shanghai` start time with an
  explicit `+0800` offset and are written only below `bench-results/`.

No performance result is recorded as complete until the configurable runner,
corpus validation, output parity, per-process VRAM sampling, raw checksums, and
three per-mode `summary.txt` files have passed.

## Post-Phase 9 formal s48 LRU evaluation

Status: COMPLETE FOR ONE REPETITION at the user's explicit stop point.

The original command requested three independent repetitions. After `run-1`
completed all 96 requests, the user asked to stop without starting `run-2`.
The result is therefore a valid single-run measurement with 64 history and 32
measured requests, not a three-run variance result.

- Beijing start time: `2026-07-22 11:04:55 +0800`.
- Configuration: LRU demand, 48 slots per layer per bank, two banks,
  `pp1024`, `tg256`, `n_ctx=2048`, `n_batch=2048`, `n_ubatch=512`, greedy,
  seed 42, and batch-1 decode.
- Expert GPU slots consume 6998.41 MiB. Peak target-process VRAM is 9920 MiB,
  so the 10 GiB gate passes with 320 MiB remaining.
- The formal runner filters raw-API DEBUG messages. `run-1/stderr.log` contains
  285 lines instead of the previous million-line CUDA graph reuse stream.
- Request-scoped runtime deltas separate prefill and decode cache accounting.
  All 96 request rows conserve `required = hits + misses`; aggregate runtime
  conservation passes with zero capacity, stale-ticket, transfer, or compute
  failures and zero early EOG requests.
- Measured prefill is 84.113 tok/s, 11.889 ms/token, with a 14.0% cache hit
  rate. Mean TTFT is 12195.0 ms.
- Measured decode is 30.701 tok/s, 32.572 ms/token wall time, and 32.505 ms
  mean TPOT with a 73.2% cache hit rate.
- Prefill/decode demand H2D is 731.52/1251.29 GiB across the 32 measured
  requests. Host DRAM remains the demand backing store; no inference-time SSD
  demand path is enabled.
- Process DRAM high-water is 39.23 GiB, including the mapped model and
  HostRamStore. This is reported separately from the 9.69 GiB GPU peak.

The v1-style human summary, structured JSON, per-request rows, commands,
source and data hashes, GPU samples, and full logs are in
`bench-results/20260722T110455+0800-lru-vram10g-s48-ec6998m-pp1024-tg256-r1/`.
Because both the slot count and DEBUG logging behavior differ from the earlier
s32 run, this single run does not isolate the speedup attributable to slots
alone. A matched no-DEBUG s32 repetition is required for that attribution.

## Post-Phase 9 unified per-layer cache optimization

Status: COMPLETE.

The formal s48 result exposed an avoidable decode-capacity loss. Each layer
allocates 96 physical expert slots, but the runtime currently divides them
into two independent 48-slot LRUs. A one-wave batch-1 decode always selects
bank zero and therefore uses only half of the allocated expert VRAM.

This optimization retains the existing allocation and Prefill wave size but
changes the cache ownership model:

- Each layer has one shared LRU over all 96 physical slots. The physical IDs
  published to graph page tables and packed routes are global IDs in `0..95`.
- `s48` remains the maximum active-expert count in one Prefill wave. Active
  experts above 48 still use exact router grouping and multiple waves.
- The two banks remain transfer-staging and event pipelines only. They no
  longer define disjoint cache address spaces.
- A wave's cache references remain live until its compute-done event has been
  inserted as a dependency on the transfer stream. Only then may a later
  transfer evict and overwrite those slots.
- Pending references are retired through the pipeline ticket's recorded layer,
  bank, wave, and generation. They are never released through the layer that
  happens to be preparing next.
- A one-wave decode retires both prior Prefill pipelines before planning, so
  all unreferenced slots in the shared cache can participate in decode LRU.
- Prefetch admission uses the same shared cache and cannot select a slot held
  by either compute pipeline.
- No extra GPU tensor is allocated. HostRamStore remains the backing store;
  there is no SSD demand path, generic eval callback, device-wide synchronize,
  or micro-batch reduction.

The implementation gate requires unit coverage for global physical IDs,
cross-half cache hits, simultaneous wave references, pipeline generation and
abort faults, and active experts above one wave. It also requires a CUDA build,
the relevant CTest regression and sanitizers, target-model token/logit parity,
offload-disabled regression, and an s48 LRU rerun under the same 10 GiB process
VRAM constraint. Performance claims will be recorded only from that rerun.

### Implementation and gate result

The runtime now owns one shared LRU per layer with 96 entries for `s48` and
keeps two banks only as transfer/event pipelines. `prepare()` retires a reused
pipeline by enqueueing its compute-done wait on the transfer backend, then
releases the pending ticket through the pipeline ticket's recorded layer. A
one-wave decode retires both prior pipelines before planning. Transfer failure
uses an abort ticket to invalidate pending loads without discarding valid hit
references. Page tables, packed routes, and H2D uploads all use global physical
IDs; no additional GPU buffer is allocated.

Evidence collected after the implementation:

- Fresh CUDA target build completed. Seven MoE CTest cases passed; the
  ASan/UBSan demand, EAMC, scheduler, and static-slot group passed 4/4.
- Target Qwen3.6 golden ran with `n_ubatch=512`, reached three Prefill waves,
  and reported zero capacity, stale-ticket, transfer-failure, or compute-abort
  counters. Patched-off top-1 matched and logit error stayed below the existing
  `0.5/0.1/0.12` thresholds.
- A real Decode smoke generated all 16 requested tokens. Its shared-cache
  runtime reported 640 one-wave Decode boundaries and metric conservation
  PASS.
- The formal s48 LRU run used the existing 96-request corpus, 64 history and
  32 measured requests, one repetition, and the requested 1024/256 token,
  2048/2048/512, greedy seed-42 configuration. The run directory is
  `bench-results/20260722T124549+0800-lru-demand-shared-cache-s48-c96-ec6998m-pp1024-tg256-r1/`.
- Measured Prefill is 88.963 tok/s and Decode is 50.113 tok/s with mean TPOT
  19.885 ms. Decode cache hit rate is 87.8%, misses are 319,688 experts, and
  Decode H2D is 569.06 GiB. The pre-optimization s48 two-LRU baseline was
  30.701 tok/s, 73.2% hit rate, 702,646 misses, and 1251.29 GiB Decode H2D.
- Relative to that baseline, Decode throughput improves 63.23%, TPOT falls
  38.82%, misses fall 54.50%, and H2D falls 54.52%. Prefill improves 5.77%.
  Peak target-process VRAM remains exactly 9920 MiB and the output-token
  SHA-256 is exactly `fe5029faf88be1bb44925506c0debea32c83d6e7bf32ace0b9e6c3af1ab0897b`.
- EAMC-only and EAMC+prefetch s48 target runs retain byte-identical logits and
  complete two request-level EAM appends with prefill isolation. A shared s8
  pressure run produced 19,200 future tasks, 148 real speculative H2D
  submissions/completions, 60 useful hits, and zero transfer or stale-ticket
  failures. Its useful/wasted bytes are recorded in the gate artifact.

Commands, raw logs, per-request rows, GPU samples, hashes, golden outputs,
numeric comparisons, and the forbidden-path audit are in
`docs/benchmarks/moe-v2/unified-cache-gate/`. This correction does not start
Phase 10: SSD remains an optional later cold tier and HostRamStore is still the
only inference backing store.

## Post-optimization reduced three-mode evaluation

Status: COMPLETE for one reduced repetition per mode.

The user requested a shorter rerun of LRU-demand, EAMC-only, and
EAMC+prefetch. The balanced workload selects two history requests and one
measured request from each of the eight existing semantic categories. Each
mode therefore runs 16 history plus eight measured requests, `pp256`, `tg64`,
`n_ctx=512`, `n_batch=512`, `n_ubatch=256`, batch-1 Decode, greedy sampling,
seed 42, `s48`, and the 96-slot shared per-layer cache. The original 96-request
corpus file is unchanged.

- LRU-demand: 86.744 Prefill tok/s, 30.537 Decode tok/s, 32.673 ms mean
  TPOT, 80.531% Decode hit rate, and 56.781 GiB measured Decode demand H2D.
- EAMC-only: 87.326 Prefill tok/s, 19.709 Decode tok/s, 50.763 ms mean
  TPOT, 82.888% Decode hit rate, and 49.909 GiB Decode demand H2D.
- EAMC+prefetch: 65.774 Prefill tok/s, 9.532 Decode tok/s, 104.743 ms mean
  TPOT, 83.212% Decode hit rate, and 48.964 GiB Decode demand H2D.
- Measured EAMC+prefetch created 614,400 future-layer tasks, submitted and
  completed 1,606 transfers, and obtained 246 hits. Predictive H2D was
  2.860 GiB: 0.438 GiB useful and 2.422 GiB wasted.
- All three modes have the exact same output-token SHA-256. All peak at
  9622 MiB target-process VRAM and pass demand conservation with zero capacity,
  stale-ticket, transfer, or compute-abort failures. EAMC appends and Prefill
  isolation pass.

On this short workload, the additional EAMC scoring cost is larger than the
H2D savings, and EAMC+prefetch's 15.32% transfer precision adds substantial
wasted traffic. LRU is the fastest tested mode. Because each mode ran once and
the Prefill sample contains only eight measured requests, this is directional
evidence rather than a promotion result. The combined summary is in
`bench-results/20260722T171944+0800-three-mode-reduced-s48-c96-h2m1-pp256-tg64-r1/`;
the three mode directories retain raw request rows, GPU samples, hashes, and
their individual summaries.
