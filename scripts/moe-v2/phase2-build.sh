#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase2}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase2}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-32}

mkdir -p "${out_dir}"

configure=(
    cmake
    -S .
    -B "${build_dir}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_ARCHITECTURES=89-real
    -DGGML_CUDA=ON
    -DGGML_CUDA_CUB_3DOT2=ON
    -DGGML_NATIVE=OFF
    -DLLAMA_BUILD_TESTS=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_EXAMPLES=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_UI=OFF
    -DLLAMA_BUILD_APP=OFF
)

{
    printf '%q ' "${configure[@]}"
    printf '\n'
} > "${out_dir}/configure-command.txt"

{
    time "${configure[@]}"
} > "${out_dir}/configure-output.txt" 2>&1

cmake -LA -N "${build_dir}" > "${out_dir}/cmake-cache.txt"

build=(cmake --build "${build_dir}" --parallel "${jobs}")
{
    printf '%q ' "${build[@]}"
    printf '\n'
} > "${out_dir}/build-command.txt"

{
    time "${build[@]}"
} > "${out_dir}/build-output.txt" 2>&1

find "${build_dir}/bin" -maxdepth 1 -type f -printf '%f %s bytes\n' \
    | sort > "${out_dir}/build-artifacts.txt"

sha256sum \
    "${build_dir}/bin/llama-bench" \
    "${build_dir}/bin/llama-cli" \
    "${build_dir}/bin/llama-completion" \
    "${build_dir}/bin/llama-debug" \
    "${build_dir}/bin/llama-moe-repack" \
    "${build_dir}/bin/test-moe-store" \
    "${build_dir}/bin/test-moe-telemetry" \
    > "${out_dir}/build-artifacts-sha256.txt"
