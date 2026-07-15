#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase2}
source_scope=(
    ':!docs/benchmarks/moe-v2/phase2'
    ':!build-phase2'
    ':!build-phase2-data'
    ':!build-phase2-sanitize'
)
implementation_scope=(include src common examples tools tests)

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
    printf '\nBackend/device synchronization in Phase 2 implementation:\n'
    rg -n 'backend_synchronize|sched_synchronize|cudaDeviceSynchronize' \
        src/llama-moe-store.cpp src/llama-moe-store.h tools/moe-repack tests/test-moe-store.cpp || true
    printf '\nMutable singleton/runtime candidates in Phase 2 implementation:\n'
    rg -n 'static.*(mutex|unique_ptr|shared_ptr|store|runtime|instance)' \
        src/llama-moe-store.cpp src/llama-moe-store.h || true
    printf '\nGPU slot, EAMC, prefetch, or SSD implementation in Phase 2 source:\n'
    rg -ni 'gpu.?slot|eamc|prefetch|ssd' \
        src/llama-moe-store.cpp src/llama-moe-store.h tools/moe-repack/main.cpp tests/test-moe-store.cpp || true
    printf '\nPinned full-store allocation candidates:\n'
    rg -n 'host_buffer|cudaHostAlloc|mlock|pinned|pin_memory' \
        src/llama-moe-store.cpp src/llama-moe-store.h || true
} > "${out_dir}/forbidden-path-audit.txt"
