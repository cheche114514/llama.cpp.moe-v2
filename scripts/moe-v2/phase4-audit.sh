#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase4}
source_scope=(
    ':!docs/benchmarks/moe-v2/phase4'
    ':!build-phase4'
    ':!build-phase4-sanitize'
)
implementation_scope=(include src common examples tools tests ggml)

mkdir -p "${out_dir}"

git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${source_scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${source_scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${source_scope[@]}" > "${out_dir}/source-diff.patch"

{
    printf 'Added generic eval callback page-fault lines:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*(set_eval_callback|callback_eval)' || true
    printf '\nAdded n_ubatch assignments:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*n_ubatch[[:space:]]*=' || true
    printf '\nBackend/device-wide synchronization in Phase 4 implementation:\n'
    rg -n 'backend_synchronize|sched_synchronize|cudaDeviceSynchronize' \
        src/llama-moe-demand.cpp src/llama-moe-demand.h || true
    printf '\nEvent synchronization in Phase 4 implementation (router event only):\n'
    rg -n 'event_(record|wait|synchronize)' src/llama-moe-demand.cpp src/llama-moe-demand.h || true
    printf '\nMutable process-global runtime candidates:\n'
    rg -n '^[[:space:]]*static[[:space:]].*(mutex|unique_ptr|shared_ptr|store|runtime|instance)' \
        src/llama-moe-demand.cpp src/llama-moe-demand.h src/llama-model.cpp || true
    printf '\nEAMC, predictive prefetch, or SSD implementation:\n'
    rg -ni 'eamc|prefetch|ssd|fread' \
        src/llama-moe-demand.cpp src/llama-moe-demand.h tests/test-moe-demand.cpp tests/test-moe-scheduler.cpp || true
    printf '\nRuntime HostRamStore access sites (demand upload only):\n'
    rg -n 'store_\.(get|entry)' src/llama-moe-demand.cpp || true
    printf '\nFull-store pinned allocation candidates:\n'
    rg -n 'cudaHostAlloc|mlock|pin_memory' src/llama-moe-demand.cpp src/llama-moe-demand.h || true
} > "${out_dir}/forbidden-path-audit.txt"
