# MoE Expert Offload v2 Architecture

## Purpose

The v2 runtime adds bounded-GPU-memory MoE expert execution to llama.cpp while
preserving the upstream path when disabled. The implementation is staged so
that observation, storage correctness, slot correctness, demand scheduling,
prefill execution, asynchronous overlap, and prediction are independently
testable.

This file defines the intended architecture and invariants. A component is not
implemented merely because it is described here. Actual completion is recorded
in `docs/v2-progress.md`.

## Initial supported scope

- One llama model in one process
- One CUDA device selected for the model
- One active semantic user request
- Batch-1 decode for EAMC
- One validated MoE architecture and quantization layout at first
- Dense weights, attention, KV cache, and non-expert tensors use upstream
  placement and execution
- Expert weights are the only dynamically managed model weights
- Host DRAM is the authoritative first backing store

Unsupported device topologies, model layouts, or request concurrency must fail
with a clear error. They must not silently enter an untested fallback.

## Ownership and lifetime

The runtime is owned by a loaded model and a concrete device. It is not a
process-global singleton.

```text
llama_model
  `- moe_runtime (optional, one per participating device)
       |- expert manifest and HostRamStore
       |- GPU slot cache and logical-to-physical page table
       |- transfer scheduler and event tickets
       |- decode EAMC corpus
       `- metrics

llama_context
  `- moe_request_state (optional, one active semantic request)
       |- prefill telemetry counters
       |- current decode iEAM
       `- accumulated decode rEAM
```

The runtime exists from model initialization until the final model owner is
released. A request state begins once per user request, survives every prefill
chunk and decode token, and ends once when generation is completed or canceled.
Context destruction must not shut down resources still owned by another model
or context.

## Disabled path

`offload=false` is the default. In that state:

- No offload worker, event pool, profiler, corpus, or slot mapping is created.
- No extra mutex or virtual dispatch is placed in the token hot path.
- Upstream tensor placement and graph scheduling remain authoritative.
- Public structure layout does not depend on a private build macro.
- Stock and Patched-off are built from the same upstream commit and compared
  with the same harness.

## Core components

### ExpertManifest

The manifest binds expert slices to one exact model and schema. Each entry
contains layer, logical expert, tensor kind, type, shape, stride, source offset,
length, alignment, and checksum. Ragged expert counts and fused gate-up layouts
must be represented explicitly.

Invalid schema, model fingerprint, range, overlap, alignment, quant block, or
checksum is a model-load error. A missing entry never becomes a zero-length
expert.

### HostRamStore

The first store owns ordinary host DRAM copies of expert groups. A bounded set
of pinned staging buffers is used for DMA. The full expert store is not pinned.

SSD is deliberately absent from this component's first implementation. A later
NvmeStore may feed a bounded host cache, but compute always consumes a host-ready
expert before H2D begins.

#### Phase 2 storage implementation

Phase 2 adds an offline `llama-moe-repack` tool and a read-only
`llama_moe_host_ram_store`. The store is deliberately not connected to model
loading or graph execution yet. Constructing one requires an explicit path and
optionally the SHA-256 of the exact source GGUF; default inference never opens
or allocates it.

The on-disk file contains a fixed little-endian header, a fixed-size manifest
table, alignment padding, and physically repacked expert slices. Each entry is
keyed by `(layer, expert, kind)` and records:

- source tensor index and name
- tensor type, rank, shape, and byte strides
- source and store byte ranges
- required alignment
- SHA-256 of the individual expert slice

Every expert slice begins at its own alignment boundary. The initial schema
accepts the target model's separate `gate`, `up`, and `down` tensors and a
synthetic fused `gate_up` plus `down` layout. It accepts Q4_K, Q5_K, and Q6_K
expert payloads only; another layout or type fails explicitly rather than
being interpreted heuristically.

Opening a HostRamStore loads the exact file size into one ordinary byte
allocation, parses the embedded manifest, and validates the complete payload
before exposing any slice pointer. Validation includes schema sizes, endian
marker, dimensions, quantization block layout, tensor identity, duplicate and
missing keys, source/store bounds, overlap, alignment, table hash, optional
model fingerprint, and every slice checksum. The full allocation is never
pinned. Direct I/O reuses `llama_file` alignment handling for the initial
file-to-DRAM load only; it is not an SSD runtime tier.

The repacker writes a temporary file and publishes it with one rename after all
payload and metadata writes complete. It refuses to overwrite an existing
store or modify the source GGUF. Phase 2 keeps this storage object standalone;
model/device ownership begins only when a later phase integrates the optional
runtime.

### GpuSlotCache

GPU memory is a fixed byte budget divided into compatible slot classes. A
logical expert group is installed atomically enough that gate/up/down cannot be
observed as a partially updated group.

Each slot tracks:

```text
ABSENT -> HOST_READY -> H2D_PENDING -> RESIDENT
RESIDENT -> PINNED_FOR_COMPUTE -> RESIDENT -> EVICTABLE
```

An SSD tier may later add `READ_PENDING` before `HOST_READY`.

Every reuse of physical storage increments a generation. A completion event is
accepted only when its slot and generation still match. Inflight or referenced
slots cannot be evicted. The page table becomes compute-visible only after the
required H2D ticket completes.

#### Phase 3 static-slot implementation

Phase 3 implements the correctness subset of this design with a complete,
immutable resident set. It creates one physical slot for every logical expert
in every routed layer. This deliberately has the same expert VRAM capacity as
full resident execution; bounded capacity, `ABSENT` entries, replacement, and
demand tickets remain Phase 4 work.

When `moe_static_slots_path` is set, source expert tensors remain in the CPU
mmap buffer while dense, attention, router, shared-expert, and other weights
keep their upstream placement. After normal model loading, a model-owned
runtime performs these steps once:

```text
source GGUF SHA-256
  -> strict HostRamStore open and complete validation
  -> allocate per-layer GPU slot tensors and I32 page tables
  -> upload each complete gate/up/down expert group
  -> publish slot tensor and page-table pointers to graph construction
```

The Phase 3 page table is identity-mapped but is still an explicit GPU tensor.
The graph keeps upstream router IDs logical for telemetry and routing-weight
lookup, then makes the selected ID view contiguous, flattens it, applies one
device `GET_ROWS` against the page table, and restores the original
`[top_k, n_tokens]` shape for every slot-backed `MUL_MAT_ID`. This avoids an
I32 repeat, which CUDA does not support, and does not move the mapping to CPU.

Slot groups and page tables are allocated in one buffer owned below the model.
The HostRamStore remains ordinary DRAM backing and is retained for the model
lifetime, but Phase 3 inference never calls it after initialization. There is
no transfer worker, event ticket, slot generation, refcount, eviction, or
prefetch queue yet.

The initial integration is intentionally restricted to a single CUDA device,
`qwen35moe`, one file-backed GGUF, a complete expert store, no MTP side model,
and expert tensors without separate bias or scale sidecars. Unsupported cases
fail during model loading.

#### Phase 4 bounded LRU implementation

Phase 4 replaces the immutable all-expert allocation with a configured number
of complete expert-group slots per layer. Each model-owned layer state contains
a deterministic LRU cache, logical-to-physical page table, monotonically
increasing cache version, per-slot generation/refcount/state, and at most one
pending compute ticket per transfer pipeline. Planning is transactional: allocation and eviction are
computed on copies, H2D is enqueued, the page table is enqueued after the
payload, and only then is the new state committed.

```text
router IDs ready
  -> deduplicate exact logical IDs in router order
  -> protect resident hits and choose empty/LRU victims
  -> enqueue complete gate/up/down HostRamStore slices to GPU slots
  -> enqueue the complete logical-to-physical page table
  -> commit generation/refcount ticket
  -> execute page-table GET_ROWS and expert segment
```

The compute-done event for a transfer pipeline is inserted as a dependency on
the transfer stream before that pipeline's cache ticket is released. Only a
matching `(slot, generation)` reference can be completed or released;
referenced and H2D-pending slots are not eviction candidates. Required payload
and page-table uploads share the transfer stream, so publication remains
ordered without a backend/device-wide barrier.

Phase 4 intentionally fails when one router boundary has more unique active
experts than configured slots. It does not split the micro-batch or reduce
`n_ubatch`; expert waves are Phase 5. Full-capacity caches choose identity slots
when available, while bounded caches use deterministic first-empty then LRU
placement.

### RouterBridge

The router boundary produces exact top-k IDs and token counts. The preferred
data path compacts unique expert IDs and counts on the device, then performs an
asynchronous D2H of only that small result. Strided tensors are read according
to their `nb[]` layout.

The generic graph eval callback is not a production page-fault mechanism. The
implementation must extend the existing MoE scheduler split or use an explicit
MoE operation/subgraph contract.

#### Phase 1 telemetry implementation

Phase 1 implements observation only. A context created with
`moe_activation_trace=false` has no telemetry owner and does not register
router outputs or issue router copies. The opt-in path has these steps:

```text
final selected_experts view for each MoE layer
  -> retain the view and its argsort view_src as graph outputs
  -> submit the complete upstream graph
  -> enqueue stride-aware D2H into a per-context pinned host group
  -> finish at the context's normal synchronize point
  -> accumulate exact prefill or decode L x E token counts
```

The `argsort_top_k` result is a view over a full argsort tensor. Retaining only
the view does not protect its backing allocation, so both the view and
`view_src` are graph outputs while telemetry is enabled. The D2H respects
`nb[1]`; it never assumes token rows are adjacent.

Pending router bytes are bounded per context. CUDA uses the device's host
buffer type and asynchronous 2D copies on the graph backend stream. A backend
without asynchronous device-to-host support synchronizes once for the whole
backend group in an ubatch before copying all router rows; it does not
synchronize once per MoE layer. Counts are accumulated after completion, not
inside the per-layer graph path.

Phase selection is explicit when the caller sets it. The default `AUTO` mode
classifies a multi-token `llama_decode` call as prefill and a single-token call
as decode; all ubatches produced by one logical call retain that phase. This
classification is telemetry metadata only. It is not the semantic request
lifecycle required by decode EAMC in Phase 8.

#### Phase 4 demand boundary implementation

Phase 4 adds `GGML_TENSOR_FLAG_MOE_BOUNDARY` and a dedicated scheduler callback
whose only production use is the bounded MoE page-table segment. The scheduler
creates a split immediately before the marked `GET_ROWS`. It first submits the
router segment, then the callback copies the contiguous logical IDs into a
bounded pinned buffer, records and waits for a backend event, performs the
model-owned demand plan/uploads, and finally submits the expert segment.

The exact top-k view and its argsort backing tensor are both retained as graph
outputs while a page table is active. This is required for CUDA top-k fusion:
retaining only the downstream physical-ID tensor permits allocator reuse of
the router backing and changes selected experts. This lifetime rule is covered
by target golden logits and is shared with Phase 1 telemetry.

The dedicated callback is separate from `ggml_backend_sched_eval_callback`.
Disabled models do not install it, do not mark MoE boundary tensors, and retain
the upstream split topology.

The Phase 4 target requires the router and expert segment to resolve to the
same backend instance on the runtime device. A different stream/backend is
rejected because Phase 4 has not yet introduced the cross-stream event graph
required for safe staging reuse; that is Phase 6 work.

#### Phase 5 expert waves

Phase 5 extends the dedicated boundary rather than the generic eval callback.
The exact logical routes are planned once at wave zero. First-seen active
experts are partitioned into slot-sized waves; no route is changed,
renormalized, or deduplicated.

For multi-wave graphs, each wave packs active tokens but retains the upstream
top-k dimension:

```text
logical top-k [K,T]
  -> active experts in deterministic waves
  -> packed token map [T]
  -> packed original-route map [K,T]
  -> distinct physical slots + zero/one presence [K,T]
  -> gathered input [D,1,T]
  -> existing MUL_MAT_ID gate/up/down [D,K,T]
  -> GET_ROWS_BACK to original route positions
  -> upstream ordered top-k aggregation
```

Inactive routes never duplicate a physical ID within one packed token. This
is required by the CUDA `MUL_MAT_ID` helper. They execute against a distinct
safe slot but are multiplied by exact zero before scatter. Empty graph waves
use the same safe-ID rule and contribute zero. A single-wave graph bypasses
packing and uses the Phase 4 page-table path.

The two transfer pipelines are model/device scoped. Expert storage uses one
shared per-layer LRU and one global physical-ID page table spanning the whole
GPU allocation. The pipeline bank selects only staging buffers, route-control
buffers, and event tickets; it does not select a cache address space. Phase 6
moves expert and route-control H2D to a second backend instance for the same
device. Graph-local route control
tensors remain output-retained leaves; marking them as application inputs
creates scheduler copies and can publish the mask to a tensor the expert split
does not read.

### TransferScheduler

The scheduler owns bounded queues and event tickets. Priority order starts with:

1. Current required demand miss
2. Near-future decode prefetch
3. Far-future decode prefetch

Stale speculative tasks can be canceled before starting or deprioritized after
new router evidence. Demand waits only for its required tickets. A layer never
uses a full backend or device synchronization as its dependency mechanism.

Phase 6 uses two event directions per transfer pipeline. `transfer-ready` is
recorded after expert, page-table, presence, and route-control H2D on the
transfer stream; the compute stream waits on only that bank event. After the
expert split is submitted, `compute-done` is recorded on the compute stream;
the transfer stream waits on it before reusing the pipeline. The associated
cache ticket is released only after that wait is enqueued, so a shared-cache
slot cannot be overwritten while either pipeline still reads it. A generation
ticket requires `transfer-pending -> transfer-ready -> compute-queued -> idle`;
stale, duplicated, missing, or canceled transitions cannot publish a reusable
pipeline.

HostRamStore stays ordinary DRAM. Expert payloads are copied into dynamically
sized but wave-capacity-bounded pinned staging for the selected pipeline. The
host waits only for that pipeline's old transfer-ready event before overwriting its
staging source. This wait does not wait for expert compute: the transfer stream
separately carries the compute-done dependency. Once the current layer's exact
router result is known, submitting one wave may enqueue the exact next wave's
expert H2D into the other bank. This deterministic intra-layer lookahead is
part of the wave pipeline; it does not predict experts and is not EAMC or the
future multi-layer prefetch queue introduced only in Phase 9.

### Unified per-layer cache correction

The GPU allocation remains `2 * slots_per_prefill_wave` physical expert slots
per layer, but the cache directory spans that entire allocation. A wave still
uses at most `slots_per_prefill_wave` distinct experts, while decode batch 1
can use every physical ID in the shared cache. Two wave tickets may reference
different halves simultaneously. Before any transfer pipeline is reused, its
compute-done event is inserted on the transfer stream and its ticket is retired
through the recorded owning layer. This makes shared-slot eviction safe without
a backend-wide synchronization.

### Metrics

Default metrics are bounded counters and accumulated durations. Detailed event
timelines require an explicit trace mode and are written in batches outside the
token critical path. Overlapping durations are not summed and presented as a
partition of wall time.

## Prefill execution

Prefill does not use EAMC in the first production version. It performs only:

- Exact top-k and per-expert token-count telemetry
- Active-expert compaction
- Token grouping and gather maps
- Expert-major batched compute
- Router-weighted scatter-add
- Expert waves when active experts exceed available slots
- Double-buffered next-wave H2D and current-wave compute

For one upstream-selected micro-batch:

```text
router top-k
  -> compact active experts and token groups
  -> partition active experts into slot-sized waves
  -> for each wave:
       make required experts resident
       gather token rows
       run batched expert GEMM
       scatter-add with router weights
```

The implementation preserves the user's effective `n_ubatch`. Slot pressure is
resolved by waves, not by setting `n_ubatch` to 1. Phase 5 establishes correct
wave execution and the double-buffer structure. Phase 6 supplies the explicit
cross-stream dependencies; its gate uses a device-side Nsight CUDA trace to
measure H2D/kernel interval intersections rather than host enqueue timestamps.
The measured 482-token target trace reached 2.8436% H2D/kernel overlap. Phase 7
then measured the same implementation in controlled runtime-cold and warm
states. Its bounded 48-slot LRU reached 86.897 pp512 and 43.362 tg128 warm,
versus 5121.157 and 159.036 for Stock. This is the credible baseline for later
decode eviction and prefetch comparisons, not a claim that the current demand
path is already competitive.

Phase 7's `demand_stall_us` measures host-visible blocking while a transfer
source or slot bank becomes safe for staging reuse. It does not capture every
device-side interval in which expert compute waits for demand data. Device
overlap claims continue to use the Phase 6 CUDA timestamp trace; the two
metrics are intentionally not conflated.

The following operations are forbidden during prefill even when decode EAMC is
enabled:

- EAMC neighbor search
- EAMC victim scoring
- EAMC corpus insertion
- Predictive EAMC prefetch task creation
- EAMC sidecar persistence

## Decode activation model

For decode iteration `t`, `iEAM_t[l,e]` is the number of tokens routed to expert
`e` at MoE layer `l`. The first version supports batch 1, so each row sums to
the configured top-k after that row is observed. Counts are retained even when
the same expert occurs in repeated observations; a boolean unique set is not an
EAM.

The complete decode request matrix is:

```text
rEAM_decode[l,e] = sum over all decode iterations t of iEAM_t[l,e]
```

Prefill counts never contribute to `rEAM_decode`. The decode request appends one
complete `rEAM_decode` to the decode EAMC only at semantic request end.

At a router boundary, the progressively observed current request EAM is matched
against historical complete decode `rEAM` entries using only comparable rows.
One query produces the future-layer probability data used until newer evidence
arrives. Victim scoring must not repeat the corpus search.

## Decode EAMC

The Phase 8 decode EAMC is an in-memory, model-owned corpus with fixed entry and
therefore fixed byte capacity. Each entry stores a request ID, token counts,
and a cached norm. Matrix dimensions and model binding belong to the enclosing
corpus/model owner; there is no Phase 8 sidecar schema to duplicate them into.

When the collection is full, a completed new request replaces the existing
entry with the smallest cosine distance to the new request. This retains recent
evidence while removing a redundant representative. FIFO replacement is not
allowed.

Prediction uses multiple valid neighbors:

1. Match the observed current decode signal against complete historical decode
   request EAMs.
2. Aggregate neighbor token counts for future rows.
3. Normalize each future row once to produce probabilities.
4. Convert probabilities to a global transfer priority.
5. Apply layer proximity exactly once in that priority conversion.
6. Submit bounded future-layer prefetch tasks.

Phase 8 implements steps 1-5 only for decode eviction. Phase 9 implements step
6 behind a separate opt-in. Similarity is evaluated only over rows already
observed in the current partial request. Zero-similarity entries are not
neighbors. Positive neighbors are similarity weighted, every output row is
normalized in one pass, and layer proximity is applied once when the
probability row becomes an eviction priority. The current layer has proximity
one; Phase 9 uses the same one-pass matrix conversion to assign nontrivial
distances to future-layer tasks.

The LRU planner chooses the lowest predicted-use priority among slots that are
already legal victims, with ordinary recency as its deterministic tie-breaker.
EAMC cannot evict referenced, pending, protected, or otherwise ineligible
slots, and it does not change the exact router-required expert set.

EAMC-only means EAMC influences decode eviction but creates no prefetch tasks.
EAMC+prefetch is valid only when future-layer tasks enter the transfer queue and
their precision, recall, coverage, lateness, and wasted bytes are measured.

### Phase 9 predictive prefetch

One decode router observation performs one corpus query. The result contains
the current-layer victim priorities and up to the configured number of future
rows. Each future row contributes its highest-probability experts to a bounded
model-owned queue. A task is keyed by request epoch, target layer, and logical
expert, so newer evidence coalesces duplicates rather than growing the queue.

The queue orders direct demand before speculative work, then uses the pEAM
probability multiplied by layer proximity exactly once. The production demand
path does not wait in this queue: it submits required misses first. Only after
the current transfer-ready dependency is recorded may the runtime submit one
speculative expert. The first version intentionally allows at most one
speculative H2D in flight. This bounds pinned memory and the amount of already
submitted CUDA work that cannot be canceled.

Speculative admission has no compute reference and never pins a cache slot. It
publishes `h2d_pending` metadata with a generation ticket, copies one complete
expert group from HostRamStore through a dedicated reusable pinned buffer, and
records a dedicated transfer event. At the target layer, the host waits only
for that task event. A matching expert becomes an ordinary resident cache hit;
an incorrect or stale transfer becomes an evictable resident and its bytes are
reported as wasted. A generation mismatch is rejected.

Queued tasks whose epoch is obsolete or whose target boundary has arrived are
canceled before submission. Explicit request end/cancel and context destruction
also drain the request epoch at a safe point. Already submitted work is not
claimed to be cancelable; it is completed, generation checked, and accounted.

Prediction precision and recall use the exact set relationship at each target
layer: predicted candidates, actual unique router experts, and their
intersection are recorded separately from transfer submissions and cache hits.
H2D bytes are partitioned into useful, wasted, and still-in-flight bytes; the
Phase 9 request safe-point gate requires no remainder. Prefill never creates a
prediction registry, queue task, speculative admission, or transfer.

Phase 8 has no sidecar implementation. Any later checkpoint must occur in a
background worker or explicit safe point; no token or router boundary may
perform synchronous sidecar persistence.

### Phase 8 request lifecycle

The public begin/end/cancel operations make semantic ownership explicit:

```text
begin request
  -> zero context-owned decode rEAM
  -> process zero or more prefill chunks (EAMC pointer is null)
  -> process batch-1 decode calls and accumulate exact top-k counts
  -> end: append one complete nonempty rEAM at a safe point
     or cancel: discard it without corpus mutation
```

The model-owned corpus admits one active request in the first supported
topology, including across multiple contexts. AUTO phase is available to API
users, but the completion integration explicitly marks prompt chunks as
prefill and generated-token calls as decode so a one-token final prompt chunk
cannot be misclassified. Interactive multi-turn completion is rejected until
it has equally explicit per-turn request boundaries.

## Phase dependency

```text
Phase 0 Stock baseline
  -> Phase 1 telemetry only
  -> Phase 2 manifest and HostRamStore
  -> Phase 3 static slots
  -> Phase 4 event-ticket LRU demand path
  -> Phase 5 correct prefill waves
  -> Phase 6 measured asynchronous overlap
  -> Phase 7 credible LRU performance baseline
  -> Phase 8 decode-only EAMC eviction
  -> Phase 9 decode-only EAMC prefetch
  -> Phase 10 optional SSD cold tier
```

No later phase may be used to hide a failed earlier gate.
