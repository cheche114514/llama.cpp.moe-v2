#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase1}

source_scope=(
    ':!docs/benchmarks/moe-v2/phase1'
    ':!build-phase1'
)

implementation_scope=(include src common examples tools tests)

mkdir -p "${out_dir}"

git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${source_scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${source_scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${source_scope[@]}" > "${out_dir}/source-diff.patch"

{
    printf 'Added generic eval callback or callback page fault lines:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*(set_eval_callback|eval_callback|fread)' || true
    printf '\nAdded n_ubatch assignments:\n'
    git diff HEAD --unified=0 -- "${implementation_scope[@]}" | rg '^\+.*n_ubatch[[:space:]]*=' || true
    printf '\nTelemetry synchronization sites:\n'
    rg -n 'backend_synchronize|sched_synchronize' src/llama-moe-telemetry.cpp src/llama-context.cpp
    printf '\nMutable static or singleton candidates in telemetry implementation:\n'
    rg -n 'static.*(mutex|unique_ptr|shared_ptr|telemetry|runtime|instance)' \
        src/llama-moe-telemetry.cpp src/llama-moe-telemetry.h src/llama-context.cpp || true
    printf '\nEAMC, slot, prefetch, SSD, or manifest additions in Phase 1 implementation:\n'
    rg -ni 'eamc|slot|prefetch|ssd|manifest' \
        src/llama-moe-telemetry.cpp src/llama-moe-telemetry.h tests/test-moe-telemetry.cpp || true
} > "${out_dir}/forbidden-path-audit.txt"
