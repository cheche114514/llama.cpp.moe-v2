#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase7}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase7}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

for target in test-moe-scheduler test-moe-static-slots; do
    command=(compute-sanitizer --tool memcheck --error-exitcode 99 --leak-check full "${build_dir}/bin/${target}")
    printf '%q ' "${command[@]}" > "${out_dir}/compute-sanitizer-${target}-command.txt"
    printf '\n' >> "${out_dir}/compute-sanitizer-${target}-command.txt"
    { time "${command[@]}"; } > "${out_dir}/compute-sanitizer-${target}-output.txt" 2>&1
done
