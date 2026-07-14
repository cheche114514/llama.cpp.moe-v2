#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-stock}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase0}
vocab_dir=${VOCAB_DIR:-models/ggml-vocabs}

mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

{
    time git -C "${vocab_dir}" lfs pull
} 2>&1 | tee "${out_dir}/git-lfs-pull-output.txt"

tokenizer_test=(
    ctest
    --test-dir "${build_dir}"
    -R '^test-tokenizers-ggml-vocabs$'
    --output-on-failure
    --timeout 900
    -j 1
)

{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${tokenizer_test[@]}"
    printf '\n'
} | tee "${out_dir}/ctest-tokenizers-rerun-command.txt"

{
    time "${tokenizer_test[@]}"
} 2>&1 | tee "${out_dir}/ctest-tokenizers-rerun-output.txt"

backend_test=(
    ctest
    --test-dir "${build_dir}"
    -R '^test-backend-ops$'
    --output-on-failure
    --timeout 3600
    -j 1
)

{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${backend_test[@]}"
    printf '\n'
} | tee "${out_dir}/ctest-backend-ops-rerun-command.txt"

{
    time "${backend_test[@]}"
} 2>&1 | tee "${out_dir}/ctest-backend-ops-rerun-output.txt"
