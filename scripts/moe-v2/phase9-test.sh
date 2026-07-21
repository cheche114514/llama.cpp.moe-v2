#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase9}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase9}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

unit_command=(ctest --test-dir "${build_dir}" -R '^test-moe-(demand|eamc|scheduler|static|static-slots|store|telemetry)$' --output-on-failure)
printf '%q ' "${unit_command[@]}" > "${out_dir}/unit-test-command.txt"
printf '\n' >> "${out_dir}/unit-test-command.txt"
{ time "${unit_command[@]}"; } > "${out_dir}/unit-test-output.txt" 2>&1

ctest --test-dir "${build_dir}" --show-only=json-v1 > "${out_dir}/ctest-list.json"
if [[ "${SKIP_REGRESSION:-0}" == 1 ]]; then
    exit 0
fi
regression_command=(ctest --test-dir "${build_dir}" --label-regex main --timeout 3600 --output-on-failure)
printf '%q ' "${regression_command[@]}" > "${out_dir}/ctest-command.txt"
printf '\n' >> "${out_dir}/ctest-command.txt"
{ time "${regression_command[@]}"; } > "${out_dir}/ctest-output.txt" 2>&1
