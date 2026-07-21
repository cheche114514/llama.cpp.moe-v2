#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase8}
mkdir -p "${out_dir}"
scope=(':!docs/benchmarks/moe-v2/phase8' ':!build-phase8' ':!build-phase8-sanitize')
git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${scope[@]}" > "${out_dir}/source-diff.patch"
{
    printf 'Generic eval callback additions:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*(set_eval_callback|callback_eval)' || true
    printf '\nn_ubatch assignments:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*n_ubatch[[:space:]]*=' || true
    printf '\nAdded per-layer backend/device-wide synchronize:\n'; git diff HEAD -U0 -- src/llama-moe-* ggml/src/ggml-backend.cpp | rg '^\+.*(backend_synchronize|sched_synchronize|cudaDeviceSynchronize)' || true
    printf '\nSSD or synchronous file read:\n'; git diff HEAD -U0 -- src tools tests | rg '^\+.*(SSD|fread)' || true
    printf '\nPredictive prefetch construction:\n'; git diff HEAD -U0 -- src tools tests | rg '^\+.*(enqueue.*prefetch|prefetch.*(push|emplace)|class.*prefetch.*queue)' || true
    printf '\nMutable process-global runtime:\n'; git diff HEAD -U0 -- src/llama-moe-* src/llama-model.cpp | rg '^\+.*static[[:space:]].*(runtime|corpus|request|store|mutex|instance)' || true
} > "${out_dir}/forbidden-path-audit.txt"
