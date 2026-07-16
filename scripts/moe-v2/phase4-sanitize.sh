#!/usr/bin/env bash

set -euo pipefail

build_dir=${SANITIZE_BUILD_DIR:-build-phase4-sanitize}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase4}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-32}

mkdir -p "${out_dir}"

configure=(
    cmake
    -S .
    -B "${build_dir}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=RelWithDebInfo
    -DGGML_CUDA=OFF
    -DGGML_NATIVE=OFF
    -DLLAMA_SANITIZE_ADDRESS=ON
    -DLLAMA_SANITIZE_UNDEFINED=ON
    -DLLAMA_BUILD_TESTS=ON
    -DLLAMA_BUILD_TOOLS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_UI=OFF
    -DLLAMA_BUILD_APP=OFF
)
printf '%q ' "${configure[@]}" > "${out_dir}/sanitize-configure-command.txt"
printf '\n' >> "${out_dir}/sanitize-configure-command.txt"
{ time "${configure[@]}"; } > "${out_dir}/sanitize-configure-output.txt" 2>&1

build=(cmake --build "${build_dir}" --target test-moe-store test-moe-static test-moe-demand test-moe-scheduler --parallel "${jobs}")
printf '%q ' "${build[@]}" > "${out_dir}/sanitize-build-command.txt"
printf '\n' >> "${out_dir}/sanitize-build-command.txt"
{ time "${build[@]}"; } > "${out_dir}/sanitize-build-output.txt" 2>&1

test_command=(ctest --test-dir "${build_dir}" -R '^test-moe-(store|static|demand|scheduler)$' --output-on-failure)
printf 'ASAN_OPTIONS=detect_leaks=1 ' > "${out_dir}/sanitize-test-command.txt"
printf '%q ' "${test_command[@]}" >> "${out_dir}/sanitize-test-command.txt"
printf '\n' >> "${out_dir}/sanitize-test-command.txt"
{ time env ASAN_OPTIONS=detect_leaks=1 "${test_command[@]}"; } > "${out_dir}/sanitize-test-output.txt" 2>&1
