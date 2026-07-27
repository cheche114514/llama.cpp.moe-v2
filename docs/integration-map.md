# MoE Offload v2 Integration Map

## Baseline

- Repository: `https://github.com/ggml-org/llama.cpp.git`
- Commit: `14d3ba45f3369e75a308212399cfada5d349883b`
- Tag: `v2-upstream-baseline-20260714`
- Initial target model: Qwen3.6-35B-A3B UD-Q4_K_M

Line numbers in this document refer to the fixed baseline. They must be updated
when the upstream baseline changes.

## Primary upstream extension points

| Area | Baseline location | Current behavior | v2 direction |
| --- | --- | --- | --- |
| Router logits and gating | `src/llama-graph.cpp:1830-1866` | Builds router logits and gating probabilities | Preserve numerical routing and expose a dedicated low-cost observation boundary |
| Exact top-k | `src/llama-graph.cpp:1912-1918` | Produces `selected_experts` and names it `ffn_moe_topk` | Feed device-side unique IDs and token counts without a generic page-fault callback |
| Routing weights | `src/llama-graph.cpp:1929-1957` | Selects and normalizes expert weights | Preserve weights for wave scatter-add and golden-logit parity |
| Expert gate/up compute | `src/llama-graph.cpp:1975-2023` | Uses `MUL_MAT_ID` with fused expert tensors | Add a stable slot/page-table or explicit cached-MoE contract |
| Expert down compute | `src/llama-graph.cpp:2098-2115` | Uses routed expert output and down weights | Keep the same logical expert mapping through a complete expert group |
| Expert aggregation | `src/llama-graph.cpp:2117-2145` | Applies routing weights and sums experts | Prefill wave scatter-add must reproduce this result |
| Scheduler backend assignment | `ggml/src/ggml-backend.cpp:1013-1015` | Selects node backend | Keep upstream scheduling authoritative when offload is disabled |
| Scheduler split creation | `ggml/src/ggml-backend.cpp:1272-1316` | Splits graphs at cross-backend weight use | Extend the MoE-specific split instead of installing a generic eval callback |
| Cross-backend tensor copy | `ggml/src/ggml-backend.cpp:1352-1370` | Creates copy tensors between backends | Investigate slot-sized allocation instead of full expert tensor mirrors |
| MoE-specific active slice copy | `ggml/src/ggml-backend.cpp:1576-1660` | Reads selected IDs and asynchronously copies only used expert ranges | Replace broad synchronization with router and transfer tickets; add page table and waves |
| Backend events | `ggml/include/ggml-backend.h:124-128` | Creates, records, waits, and synchronizes events | Use event waits for required expert tickets; avoid layer-wide synchronization |
| Async tensor transfer | `ggml/include/ggml-backend.h:86-116` | Exposes async set/get/copy APIs | Reuse for compact router D2H and bounded H2D staging |
| CUDA async upload | `ggml/src/ggml-cuda/ggml-cuda.cu:714-735` | Uses asynchronous CUDA copies where supported | Validate stream ownership and event ordering for the transfer scheduler |
| CUDA event backend | `ggml/src/ggml-cuda/ggml-cuda.cu:4048-4064` | Records and waits on CUDA events | Build per-device ticket RAII around existing backend events where sufficient |

## Existing CPU-MoE path

| Area | Baseline location | Relevance |
| --- | --- | --- |
| CLI options | `common/arg.cpp:2471-2492` | `--cpu-moe` and `--n-cpu-moe` already express expert placement |
| Expert regex helpers | `common/common.h:1055-1065` | Identifies fused expert tensors and creates CPU overrides |
| Loader buffer override | `src/llama-model-loader.cpp:1164-1197` | Selects the CPU buffer type for matching expert weights |
| CPU `MUL_MAT_ID` | `ggml/src/ggml-cpu/ggml-cpu.c:1534-1706` | Groups exact IDs and computes only active experts |

The first implementation investigation must measure this path on the target
model. Its tensor identification, active-expert grouping, and backend split are
preferred foundations. v2 must not create a parallel generic loader before
these mechanisms are proven insufficient.

## Existing Direct-I/O and pinned upload path

| Area | Baseline location | Current behavior and limitation |
| --- | --- | --- |
| Public model flag | `include/llama.h:323-329` | Exposes `use_direct_io` |
| CLI flag | `common/arg.cpp:2413-2420` | Exposes `--direct-io` and `--no-direct-io` |
| Direct-I/O setup | `src/llama-model-loader.cpp:518-577` | Direct-I/O takes precedence over mmap when supported |
| Linux file open | `src/llama-mmap.cpp:183-212` | Uses `O_DIRECT` and records alignment constraints |
| Aligned file read | `src/llama-mmap.cpp:320-347` | Handles alignment with a temporary buffer when needed |
| Pinned upload resources | `src/llama-model-loader.cpp:1432-1521` | Allocates four host buffers, events, and an upload backend |
| Pipelined initial upload | `src/llama-model-loader.cpp:1584-1637` | Reads aligned chunks and asynchronously uploads them |

This code is an initial model-load pipeline, not a runtime expert store. Phase 2
should reuse its file, alignment, host-buffer, and event semantics where they
fit. Phase 6 must move transfer resources into model/device-scoped ownership and
use an explicit byte budget.

## Target model layout

Qwen MoE tensor construction uses separate fused expert tensors:

- `src/models/qwen35moe.cpp`
- `src/models/qwen3moe.cpp:40-54`
- `src/models/qwen3moe.cpp:136-151`

The manifest investigation must use actual tensor metadata from the target
Qwen3.6 model. It must not assume every architecture has separate gate/up/down
tensors or that every expert axis is always represented identically.

## Ownership candidates

`llama_model::impl` in `src/llama-model.cpp:990-1020` is the initial ownership
candidate for an optional model-scoped runtime. Device-specific state should be
contained below that model owner. Context/request state belongs with the
context, not in static locals.

Before implementation, Phase 1 must verify that adding disabled configuration
does not construct runtime state or alter the scheduler path.

## Known baseline limitations to address by phase

### Scheduler active-slice copy

- `ggml-backend.cpp:1588` synchronizes the input backend.
- `ggml-backend.cpp:1606-1607` reads IDs asynchronously and then synchronizes
  the IDs backend.
- The destination copy tensor still has the full fused expert layout.
- The path has no fixed slots, page table, slot generation, or expert waves.
- The path copies used ranges but does not expose request-level telemetry.

These are investigation targets, not proof that a second scheduler should be
created.

### Loader pipeline

- Pinned buffers and events are local to initial model load.
- Buffer count and size are loader constants, not a runtime budget.
- Direct-I/O alignment handling is file oriented and may allocate a temporary
  buffer for non-aligned reads.
- No runtime cancellation, demand priority, or slot generation exists.

### Router boundary

- The exact top-k tensor may be strided.
- Existing top-k fusion can affect which intermediate tensor is materialized.
- A production bridge must return compact IDs/counts without reading the full
  `[top_k, n_tokens]` tensor synchronously.

## v1 reference boundary

The archived v1 code may be inspected for failure modes and local experiments,
but no v1 patch is applied to this repository. In particular, v2 rejects these
v1 patterns:

- Generic eval callback page faults
- Per-layer full backend/device synchronization
- Slot-derived `n_ubatch=1`
- Current-layer synchronous file demand called prefetch
- Process-global runtime state
- One EAMC entry per `llama_decode`
- Deduplicated-set EAM counts
- FIFO EAMC replacement
- EAMC victim scoring presented as predictive prefetch

## Required Phase 0 and Phase 1 probes

1. Confirm target model tensor names, types, shapes, strides, and expert axis.
2. Trace the scheduler split count and copied expert byte ranges for
   `--cpu-moe` on prefill and decode.
3. Confirm whether the current destination allocation reserves full expert
   tensor bytes even when only selected ranges are copied.
4. Measure top-k tensor contiguity and verify exact token counts for duplicate
   expert selections.
5. Confirm CUDA event support and determine whether backend events provide the
   required transfer-stream to compute-stream dependency.
6. Confirm Direct-I/O support and alignment on the model filesystem.
7. Compare Stock and telemetry-disabled Patched-off with identical commands.

Probe results must be saved as raw Phase artifacts before an integration choice
is marked as complete.

## Phase 1 integrated observation path

Phase 1 adds no scheduler callback and does not modify `ggml-backend.cpp`.
Instead, it uses the following narrow extension points:

| Area | Phase 1 location | Implemented behavior |
| --- | --- | --- |
| Typed opt-in | `include/llama.h`, `src/llama-cparams.h` | Default-disabled context flag plus phase/reset/snapshot API |
| Exact router boundary | `src/llama-graph.cpp:1912-1928` | Registers the final IDs actually consumed by routed expert operations |
| Output lifetime | `llm_graph_result::set_outputs` | Retains both the strided top-k view and its full argsort `view_src` |
| Backend ownership | `src/llama-moe-telemetry.cpp` | Resolves each router tensor's concrete scheduler backend and groups copies by backend |
| CUDA capture | `src/llama-moe-telemetry.cpp` | Uses device host buffers and stride-aware async 2D D2H after graph submission |
| Completion boundary | `llama_context::synchronize` | Accumulates pending IDs only after normal scheduler completion |
| Bounded export | `common_moe_activation_trace_write` | Writes separate prefill/decode token-count matrices outside layer execution |

The target Qwen3.6 model uses a top-k view with `nb[1]` inherited from a
256-wide argsort tensor. A diagnostic that protected only the view produced
overwritten rows. Protecting its `view_src` made all 40 layer rows satisfy
`sum(counts) = n_tokens * top_k`; this is now covered by the model gate and is
an invariant for later RouterBridge work.

Phase 1 deliberately copies the complete `[top_k, n_tokens]` ID output because
it is an observation phase. Phase 5 will add device-side active-expert
compaction/counts for prefill planning. Phase 4 and later cannot turn this
telemetry output into a generic callback page-fault mechanism.

## Phase 2 storage integration

Phase 2 is intentionally an offline and standalone extension. No loader,
model, context, scheduler, or graph code constructs the store, so the disabled
inference path remains the Phase 1 path on the fixed upstream baseline.

| Area | Phase 2 location | Implemented behavior |
| --- | --- | --- |
| Store schema and API | `src/llama-moe-store.{h,cpp}` | Embedded strict manifest and explicit-lifetime ordinary-DRAM HostRamStore |
| GGUF discovery | `llama_moe_repack_gguf` | Reads actual architecture keys and expert tensor metadata; accepts complete separate or fused layouts only |
| Physical repack | `llama_moe_repack_gguf` | Copies every logical expert slice to its own 4096-byte-aligned range through a temporary output file |
| Store validation | `validate_manifest_and_payload` | Rejects invalid schema, dimensions, quant layout, identity, completeness, bounds, overlap, alignment, and checksums |
| Existing file abstraction | `llama_file` in `src/llama-mmap.*` | Supplies buffered or aligned direct-I/O reads into the ordinary host allocation |
| Offline interface | `tools/moe-repack/main.cpp` | Repack or verify an exact GGUF/store pair and perform deterministic source byte sampling |
| Correctness tests | `tests/test-moe-store.cpp` | Separate/fused round trips, direct I/O, lifetime, and deliberate manifest/payload corruption |

For the fixed Qwen3.6-35B-A3B UD-Q4_K_M model, discovery yields 40 layers,
256 experts, top-k 8, and 30,720 independently addressable slices: 10,240
each for gate, up, and down. The physical store includes Q4_K, Q5_K, and Q6_K
slices. These are measured Phase 2 properties, not assumptions generalized to
other model architectures.

The store currently owns all expert payload bytes in host DRAM. It does not
yet provide pinned staging buffers, GPU slots, a page table, transfer tickets,
eviction, waves, EAMC, prefetch, or SSD reads. Those integration points remain
gated by their later phases.

## Phase 3 static-slot integration

Phase 3 adds an opt-in model parameter and a narrow qwen35moe graph connection.
The default path does not construct a store or runtime and retains upstream
tensor placement.

| Area | Phase 3 location | Implemented behavior |
| --- | --- | --- |
| Typed opt-in | `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}` | `--moe-static-slots STORE`; empty/NULL remains disabled |
| Runtime ownership | `llama_model::impl` in `src/llama-model.cpp` | Owns the path string and one optional `llama_moe_static_runtime` |
| Source placement | `llama_model_base::create_tensor` | Keeps routed expert source tensors in CPU/mmap only while static slots are enabled |
| Model binding | `llama_model_base::init_moe_static_slots` | Hashes the exact one-file GGUF, validates config/device/layout, and initializes after normal tensor loading |
| Static storage | `src/llama-moe-static.{h,cpp}` | Allocates complete per-layer GPU slot groups and I32 page tables, then uploads from validated HostRamStore |
| Page-table lookup | `llm_graph_context::build_moe_ffn` | Keeps logical top-k for weights/telemetry and produces physical IDs through device `CONT -> GET_ROWS -> RESHAPE` |
| Target graph | `src/models/qwen35moe.cpp` | Supplies the model-owned page table to trunk and MTP graph construction; MTP is rejected for the first runtime |
| Host store lookup | `llama_moe_host_ram_store::entry` | Reuses the existing O(1) manifest index for load-time slice metadata checks |
| Correctness tests | `tests/test-moe-static*.cpp` | Page-table permutation/absence/fault cases and a CUDA non-identity slot-vs-logical `MUL_MAT_ID` comparison |

The target-model runtime uses a complete identity mapping. This is not a cache
capacity result: its purpose is to prove that separately allocated slot tensor
bytes, page-table IDs, and existing quantized expert kernels reproduce the
same-commit full-resident logits before mutable slots are introduced.

The runtime performs synchronous buffer writes only while the model is being
initialized. Phase 3 does not modify `ggml-backend.cpp`, use its router-driven
active-slice copy, synchronize a backend per MoE layer, install an eval
callback, or issue a HostRamStore read during graph execution.

## Phase 4 bounded demand integration

Phase 4 extends the existing backend scheduler with one semantic split type;
it does not install or repurpose the generic eval callback.

| Area | Phase 4 location | Implemented behavior |
| --- | --- | --- |
| Typed opt-in | `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}` | `--moe-demand-slots STORE` plus explicit `--moe-slots-per-layer N`; both are disabled by default |
| Runtime ownership | `llama_model::impl` in `src/llama-model.cpp` | Owns one `llama_moe_demand_runtime`, HostRamStore, device events, staging, slot tensors, page tables, caches, and metrics |
| Scheduler contract | `ggml/include/ggml{,-backend}.h`, `ggml/src/ggml-backend.cpp` | Marks the physical-ID `GET_ROWS`, creates a split before it, and invokes a dedicated MoE callback before submitting that segment |
| Context binding | `src/llama-context.cpp` | Installs the callback only for a model with demand slots and routes it back to that model owner |
| Router lifetime | `src/llama-graph.cpp` | Retains the exact top-k view and argsort backing, then exposes `CONT -> GET_ROWS -> RESHAPE` as the semantic boundary |
| LRU and tickets | `src/llama-moe-demand.{h,cpp}` | Transactional first-empty/LRU planning, generation/refcount protection, capacity failure, completion/release tickets, and bounded metrics |
| Router completion | `src/llama-moe-demand.cpp` | Uses compact I32 D2H, a backend event record, and event synchronization; adds no backend/device-wide synchronization |
| Expert upload | `src/llama-moe-demand.cpp` | Enqueues complete gate/up/down slices from HostRamStore, then enqueues the page table on the same concrete device stream |
| Quantized mapping tests | `tests/test-moe-static-slots.cpp` | Non-identity F32, Q4_K, Q5_K, and Q6_K logical/physical mappings compare with zero output error on CUDA |
| Scheduler/fault tests | `tests/test-moe-scheduler.cpp` | CPU and CUDA graphs prove the boundary split, callback order, mapping result, and callback failure propagation |
| Cache/fault tests | `tests/test-moe-demand.cpp` | Covers dimensions, deduplication, deterministic LRU, capacity failure, full-capacity identity, stale plans/tickets, refcounts, and abandoned plans |

The Phase 4 callback reads the exact router IDs rather than the existing
cross-backend weight-copy heuristic. This is necessary because the new GPU
allocation is genuinely bounded rather than a full-size mirror. The existing
CUDA async tensor and event APIs remain the transfer primitives.

Phase 4 supports only router working sets that fit one layer's configured
slots. It does not reduce `n_ubatch`, create expert waves, overlap H2D with
expert compute, query EAMC, create predictive prefetch work, or read an SSD.
Those capabilities remain behind Phases 5, 6, 8, 9, and 10 respectively.

## Phase 5 wave integration

| Area | Phase 5 location | Implemented behavior |
| --- | --- | --- |
| Wave metadata | `ggml/include/ggml.h`, `ggml/src/ggml.c` | Carries wave index/count plus route, token, presence, and physical-slot controls on the dedicated boundary |
| Scheduler publication | `ggml/src/ggml-backend.cpp` | Publishes graph-local control tensors after the router split and before the corresponding expert split |
| Wave planner/packer | `src/llama-moe-demand.{h,cpp}` | Deterministic first-seen expert waves and token-packed top-k maps with distinct safe IDs |
| Wave transfer pipelines | `src/llama-moe-demand.cpp` | Two model/device-owned staging/event pipelines over one shared per-layer LRU and global physical-ID page table |
| Gather/compute/scatter | `src/llama-graph.cpp` | Gathers active tokens, reuses upstream `MUL_MAT_ID` FFNs, scatters to original routes, and preserves ordered aggregation |
| Single-wave fast path | `src/llama-graph.cpp` | Reuses the Phase 4 direct page-table graph when the route-count upper bound fits one bank |
| Planner and CUDA tests | `tests/test-moe-{demand,scheduler,static-slots}.cpp` | Route conservation, distinct padding IDs, callback publication, failure propagation, quantized banks, and scatter-add |

Route controls are output-retained graph-local leaves, not application inputs.
This avoids scheduler input copies: publishing a presence mask to the metadata
copy while the expert split reads another copy produces zero routed weights.
The target gate verifies each layer-0 wave and a total normalized weight sum of
21 for the 21-token prompt.

## Phase 6 asynchronous transfer integration

| Area | Phase 6 location | Implemented behavior |
| --- | --- | --- |
| Scheduler stages | `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp` | Invokes the MoE callback before submission and again after success/failure so the runtime can fence compute completion |
| Transfer ownership | `src/llama-moe-demand.{h,cpp}` | Owns a second backend instance for the same model device; disabled mode constructs none |
| Pinned staging | `src/llama-moe-demand.cpp` | Copies ordinary HostRamStore slices into per-pipeline pinned buffers bounded by one Prefill wave's capacity |
| Transfer-ready dependency | `src/llama-moe-demand.cpp` | Records after expert and route-control H2D; the compute backend waits only on the selected bank event |
| Compute-done dependency | `src/llama-moe-demand.cpp` | Records after expert split submission; the transfer backend waits before reusing a pipeline and only then releases its shared-cache ticket |
| Exact wave lookahead | `src/llama-moe-demand.cpp` | After exact current-layer router IDs are available, enqueues the next known wave into the other bank; this is deterministic double buffering, not predictive prefetch |
| Generation state machine | `src/llama-moe-demand.{h,cpp}`, `tests/test-moe-demand.cpp` | Rejects stale, duplicated, canceled, missing, and out-of-order transfer/compute tickets |
| Scheduler tests | `tests/test-moe-scheduler.cpp` | Verifies prepare/post-submit order on CPU and CUDA and prevents failed prepare from publishing completion |
| Device timeline | `scripts/moe-v2/phase6-timeline*.sh` | Captures Nsight CUDA memcpy/kernel intervals and derives overlap from device timestamps |

### Unified per-layer cache correction

The original Phase 5-9 implementation used two independent LRUs of
`slots_per_prefill_wave` entries. The current runtime keeps the same two
transfer pipelines and GPU allocation, but gives every layer one shared LRU
with `min(2 * slots_per_prefill_wave, n_expert)` entries. Page tables and
packed routes publish global physical IDs. Pipeline tickets retain cache
references until the matching compute-done event has been queued as a
transfer-stream dependency; retirement uses the ticket's owning layer rather
than the next layer being prepared. This preserves Prefill double buffering
and lets Decode use all allocated slots without a device-wide synchronize.

Graph-local controls remain output-retained leaves. Phase 6 publishes them
asynchronously from the same transfer stream as expert payloads, then includes
them in the bank's transfer-ready dependency. The router ID D2H event is waited
only on wave zero. Bank staging reuse waits on a transfer event, never a whole
backend or device synchronization.

The exact next-wave upload is fully determined by the current layer's router
output. It does not predict a future expert set and does not cross layer
boundaries. Phase 6 adds no EAMC, predictive multi-layer prefetch, SSD tier,
request corpus, or `n_ubatch` change. Credible cold/warm LRU performance
measurement is performed by Phase 7 below.

## Phase 7 benchmark and conservation integration

| Area | Phase 7 location | Implemented behavior |
| --- | --- | --- |
| Common harness | `tools/llama-bench/llama-bench.cpp` | Exposes static and demand slot modes without changing batching, prompt generation, timing, or JSON reporting |
| Full-resident fast path | `src/llama-model.cpp` | Recognizes the validated identity static mapping and avoids an unnecessary per-graph identity `GET_ROWS` |
| Metric conservation | `src/llama-moe-demand.{h,cpp}` | Accounts required experts, demand H2D bytes, host-visible staging waits, tickets, and safe bank reuse |
| Conservation tests | `tests/test-moe-demand.cpp` | Covers a valid metric set and independent failure cases |
| Cold/warm runner | `scripts/moe-v2/phase7-{run,analyze,finalize}.sh` | Separates empty-runtime-cache runs from explicit warmup plus five warm samples and labels OS page-cache state |
| Gate evidence | `docs/benchmarks/moe-v2/phase7/` | Stores commands, raw JSON/stderr, golden logits, test output, hashes, and derived comparisons |

`demand_stall_us` is a host-visible staging/reuse wait counter. It is not a
complete device-side compute-stall measurement. Phase 7 uses the Phase 6
device-timestamp trace for H2D/kernel overlap and makes no broader stall claim.
The Phase 7 audit also verifies that the benchmark work adds no EAMC, future
prefetch, SSD read, generic eval callback, `n_ubatch` override, per-layer full
synchronization, or process-global runtime.

## Phase 8 decode-only EAMC eviction integration

| Area | Phase 8 location | Implemented behavior |
| --- | --- | --- |
| Typed opt-in | `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}` | Enables bounded EAMC eviction only with demand slots; defaults remain disabled |
| Corpus ownership | `src/llama-model.cpp`, `src/llama-moe-eamc.{h,cpp}` | One mutex-protected, fixed-capacity corpus per model/device runtime; no singleton and no sidecar |
| Request ownership | `src/llama-context.{h,cpp}`, `src/llama-moe-eamc.{h,cpp}` | Explicit begin/end/cancel and phase APIs; one context-owned `L x E` decode count matrix spans all decode calls |
| Scheduler bridge | `src/llama-context.cpp` | Binds the existing dedicated MoE callback to its context and passes request state only for resolved decode; prefill passes null |
| EAMC math | `src/llama-moe-eamc.cpp` | Masked cosine against complete history, positive top neighbors, one aggregation, one normalization per row, and one proximity conversion |
| Corpus replacement | `src/llama-moe-eamc.cpp` | Replaces the historical request most similar to a completed new request when full, never FIFO |
| Victim policy | `src/llama-moe-demand.{h,cpp}` | Optional priorities reorder only legal LRU victims; required experts, refcounts, generations, and ticket rules are unchanged |
| Tool lifecycle | `tools/completion/completion.cpp`, `examples/debug/debug.cpp` | Noninteractive completion marks prompt/decode explicitly; debug proves prefill isolation; metrics are read at request safe points |
| Unit/fault tests | `tests/test-moe-{eamc,demand}.cpp` | Lifecycle, active-request conflict, counts, batch rejection, cosine, neighbors, normalization, replacement, victim selection, and no-prefetch checks |
| Gate evidence | `scripts/moe-v2/phase8-*.sh`, `docs/benchmarks/moe-v2/phase8/` | Fresh build/regression, sanitizers, target golden/lifecycle, Patched-off parity, raw results, and forbidden-path audit |

Phase 8 creates no prefetch work. Its `prefetch_tasks` metric remains zero by
construction, and target logs confirm zero prefill query/append/victim activity.
Future multi-layer queue ownership, task cancellation, precision/recall, and
EAMC+prefetch performance remain exclusively Phase 9 work.

## Phase 9 decode-only EAMC prefetch integration

| Area | Phase 9 location | Implemented behavior |
| --- | --- | --- |
| Typed opt-in | `include/llama.h`, `common/{common.h,common.cpp,arg.cpp}` | `--moe-eamc-prefetch` enables decode-only future-layer work and implies EAMC eviction; queue and lookahead bounds are explicit |
| One-pass prediction | `src/llama-moe-eamc.{h,cpp}` | One neighbor query aggregates and row-normalizes one pEAM, then applies layer proximity once across the matrix |
| Multi-layer queue | `src/llama-moe-eamc.{h,cpp}` | Bounded priority queue coalesces `(epoch, layer, expert)`, orders demand above speculative work, replaces only a lower-priority queued task, and cancels stale epochs/layers |
| Speculative cache admission | `src/llama-moe-demand.{h,cpp}` | Generation-safe admission creates no compute reference or pin; completed predictions become ordinary residents visible to exact demand |
| Actual H2D | `src/llama-moe-demand.cpp` | Copies a complete future expert from HostRamStore through one dedicated reusable pinned buffer on the existing transfer backend and records a task event |
| Demand ordering | `src/llama-moe-demand.cpp` | Current demand and exact wave work are submitted first; at most one non-cancelable speculative transfer is in flight |
| Request cancellation | `src/llama-context.cpp`, `src/llama-model.cpp` | End, cancel, and destruction drain queued work by request epoch at a synchronized request safe point |
| Metrics | `include/llama.h`, `src/llama-moe-{eamc,demand}.cpp` | Separates prediction candidates/true positives/actual experts from submitted/completed/hit/late tasks and useful/wasted H2D bytes |
| Unit/fault tests | `tests/test-moe-{eamc,demand}.cpp` | Covers ordering, bounded replacement, duplicate coalescing, stale cancellation, invalid tasks, non-pinning admission, cache-hit transition, and stale generation rejection |
| Target workflow | `tests/test-moe-prefetch-runtime.cpp` | Runs two semantic requests in one model/context, retains the model-owned corpus, clears request memory, saves second-request logits, and emits raw timing/prefetch metrics |

The first Phase 9 implementation uses one speculative in-flight ticket. This is
deliberately smaller than the multi-layer metadata queue: CUDA work already
submitted to a stream cannot be canceled, so the bound prevents a backlog from
delaying later demand. The next target boundary synchronizes only its relevant
prefetch event. No backend-wide/device-wide synchronization, generic eval
callback, SSD read, `n_ubatch` override, or process-global runtime is added.

Prefill reaches the scheduler with a null EAMC request pointer. The target
negative gate checks that neighbor queries, corpus updates, prediction tasks,
queue submissions, speculative H2D bytes, and sidecar writes all remain zero.
