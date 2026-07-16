#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase3}
source_scope=(
    ':!docs/benchmarks/moe-v2/phase3'
    ':!build-phase3'
    ':!build-phase3-sanitize'
)
implementation_scope=(include src common examples tools tests ggml)

mkdir -p "${out_dir}"

git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${source_scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${source_scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${source_scope[@]}" > "${out_dir}/source-diff.patch"

{
    printf 'Added generic eval callback or callback page-fault lines:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*(set_eval_callback|eval_callback)' || true
    printf '\nAdded n_ubatch assignments:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*n_ubatch[[:space:]]*=' || true
    printf '\nBackend/device synchronization in Phase 3 implementation:\n'
    rg -n 'backend_synchronize|sched_synchronize|cudaDeviceSynchronize' \
        src/llama-moe-static.cpp src/llama-moe-static.h tests/test-moe-static-slots.cpp || true
    printf '\nMutable static-storage runtime candidates in Phase 3 implementation:\n'
    rg -n '^[[:space:]]*static[[:space:]].*(mutex|unique_ptr|shared_ptr|store|runtime|instance)' \
        src/llama-moe-static.cpp src/llama-moe-static.h src/llama-model.cpp || true
    printf '\nPhase 4+ demand, eviction, EAMC, prefetch, or SSD implementation:\n'
    rg -ni 'demand|evict|eamc|prefetch|ssd' \
        src/llama-moe-static.cpp src/llama-moe-static.h tests/test-moe-static.cpp tests/test-moe-static-slots.cpp || true
    printf '\nRuntime HostRamStore access sites (must be constructor/upload only):\n'
    rg -n 'store_\.(get|entry)' src/llama-moe-static.cpp || true
    printf '\nFull-store pinned allocation candidates:\n'
    rg -n 'host_buffer|cudaHostAlloc|mlock|pinned|pin_memory' \
        src/llama-moe-static.cpp src/llama-moe-static.h || true
} > "${out_dir}/forbidden-path-audit.txt"
