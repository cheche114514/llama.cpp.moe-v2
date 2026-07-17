#!/usr/bin/env bash

set -euo pipefail
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase5}
mkdir -p "${out_dir}"
scope=(':!docs/benchmarks/moe-v2/phase5' ':!build-phase5' ':!build-phase5-sanitize')
git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${scope[@]}" > "${out_dir}/source-diff.patch"
{
    printf 'Generic eval callback additions:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*(set_eval_callback|callback_eval)' || true
    printf '\nn_ubatch assignments:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*n_ubatch[[:space:]]*=' || true
    printf '\nAdded backend/device-wide synchronize:\n'; git diff HEAD -U0 -- src/llama-moe-demand.* ggml/src/ggml-backend.cpp | rg '^\+.*(backend_synchronize|sched_synchronize|cudaDeviceSynchronize)' || true
    printf '\nEvent synchronization used for router completion:\n'; rg -n 'event_(record|wait|synchronize)' src/llama-moe-demand.* || true
    printf '\nEAMC/predictive prefetch/SSD:\n'; rg -ni 'eamc|predictive.prefetch|ssd|fread' src/llama-moe-demand.* tests/test-moe-* || true
    printf '\nMutable process-global runtime:\n'; rg -n '^[[:space:]]*static[[:space:]].*(runtime|store|mutex|instance)' src/llama-moe-demand.* src/llama-model.cpp || true
} > "${out_dir}/forbidden-path-audit.txt"
