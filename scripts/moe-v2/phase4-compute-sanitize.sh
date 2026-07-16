#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase4}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase4}

mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

for test_name in test-moe-static-slots test-moe-scheduler; do
    command=(
        compute-sanitizer
        --tool memcheck
        --error-exitcode 99
        --leak-check full
        "${build_dir}/bin/${test_name}"
    )
    printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/compute-sanitizer-${test_name}-command.txt"
    printf '%q ' "${command[@]}" >> "${out_dir}/compute-sanitizer-${test_name}-command.txt"
    printf '\n' >> "${out_dir}/compute-sanitizer-${test_name}-command.txt"
    { time "${command[@]}"; } > "${out_dir}/compute-sanitizer-${test_name}-output.txt" 2>&1
done
