#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase9}
mkdir -p "${out_dir}"
scope=(':!docs/benchmarks/moe-v2/phase9' ':!build-phase9' ':!build-phase9-sanitize')
git status --short > "${out_dir}/source-status.txt"
git diff HEAD --check -- . "${scope[@]}" > "${out_dir}/source-diff-check.txt"
git diff HEAD --stat -- . "${scope[@]}" > "${out_dir}/source-diff-stat.txt"
git diff HEAD --binary -- . "${scope[@]}" > "${out_dir}/source-diff.patch"
{
    printf 'Generic eval callback additions:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*(set_eval_callback|callback_eval)' || true
    printf '\nn_ubatch assignments:\n'; git diff HEAD -U0 -- include src common examples tools tests ggml | rg '^\+.*n_ubatch[[:space:]]*=[[:space:]]*1' || true
    printf '\nAdded backend/device-wide synchronize:\n'; git diff HEAD -U0 -- src/llama-moe-* ggml/src/ggml-backend.cpp | rg '^\+.*(backend_synchronize|sched_synchronize|cudaDeviceSynchronize)' || true
    printf '\nSSD or synchronous file read:\n'; git diff HEAD -U0 -- src tools tests | rg '^\+.*(SSD|fread)' || true
    printf '\nMutable process-global runtime:\n'; git diff HEAD -U0 -- src/llama-moe-* src/llama-model.cpp | rg '^\+.*static[[:space:]].*(runtime|corpus|request|store|mutex|instance|queue)' || true
} > "${out_dir}/forbidden-path-audit.txt"
test "$(wc -l < "${out_dir}/forbidden-path-audit.txt")" -eq 9
