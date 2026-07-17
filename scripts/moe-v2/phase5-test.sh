#!/usr/bin/env bash

set -euo pipefail
build_dir=${BUILD_DIR:-build-phase5}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase5}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

unit=(ctest --test-dir "${build_dir}" -R '^test-moe-(demand|scheduler|static|static-slots|store|telemetry)$' --output-on-failure)
printf '%q ' "${unit[@]}" > "${out_dir}/unit-test-command.txt"; printf '\n' >> "${out_dir}/unit-test-command.txt"
{ time "${unit[@]}"; } > "${out_dir}/unit-test-output.txt" 2>&1
ctest --test-dir "${build_dir}" --show-only=json-v1 > "${out_dir}/ctest-list.json"

regression=(ctest --test-dir "${build_dir}" --label-regex main --timeout 3600 --output-on-failure)
printf '%q ' "${regression[@]}" > "${out_dir}/ctest-command.txt"; printf '\n' >> "${out_dir}/ctest-command.txt"
{ time "${regression[@]}"; } > "${out_dir}/ctest-output.txt" 2>&1
