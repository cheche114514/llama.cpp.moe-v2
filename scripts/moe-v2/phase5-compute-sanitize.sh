#!/usr/bin/env bash

set -euo pipefail
build_dir=${BUILD_DIR:-build-phase5}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase5}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0
for name in test-moe-static-slots test-moe-scheduler; do
    command=(compute-sanitizer --tool memcheck --error-exitcode 99 --leak-check full "${build_dir}/bin/${name}")
    printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/compute-sanitizer-${name}-command.txt"
    printf '%q ' "${command[@]}" >> "${out_dir}/compute-sanitizer-${name}-command.txt"; printf '\n' >> "${out_dir}/compute-sanitizer-${name}-command.txt"
    { time "${command[@]}"; } > "${out_dir}/compute-sanitizer-${name}-output.txt" 2>&1
done
