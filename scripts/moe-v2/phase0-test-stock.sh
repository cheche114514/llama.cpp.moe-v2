#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-stock}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase0}

mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

list=(ctest --test-dir "${build_dir}" -N -L main)
{
    printf '%q ' "${list[@]}"
    printf '\n'
} > "${out_dir}/ctest-list-command.txt"
"${list[@]}" | tee "${out_dir}/ctest-list.txt"

test_command=(
    ctest
    --test-dir "${build_dir}"
    -L main
    --output-on-failure
    --timeout 900
    -j 1
)

{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${test_command[@]}"
    printf '\n'
} | tee "${out_dir}/ctest-command.txt"

{
    time "${test_command[@]}"
} 2>&1 | tee "${out_dir}/ctest-output.txt"
