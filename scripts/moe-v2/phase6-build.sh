#!/usr/bin/env bash

set -euo pipefail
build_dir=${BUILD_DIR:-build-phase6}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase6}
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-24}
cccl_source=${CCCL_SOURCE_DIR:-$(pwd)/build-phase5/_deps/cccl-src}
mkdir -p "${out_dir}"
test -d "${cccl_source}"

configure=(cmake -S . -B "${build_dir}" -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real
    -DFETCHCONTENT_SOURCE_DIR_CCCL="${cccl_source}"
    -DGGML_CUDA=ON -DGGML_CUDA_CUB_3DOT2=ON -DGGML_NATIVE=OFF
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_APP=OFF)
printf '%q ' "${configure[@]}" > "${out_dir}/configure-command.txt"; printf '\n' >> "${out_dir}/configure-command.txt"
{ time "${configure[@]}"; } > "${out_dir}/configure-output.txt" 2>&1
cmake -LA -N "${build_dir}" > "${out_dir}/cmake-cache.txt"

build=(cmake --build "${build_dir}" --parallel "${jobs}")
printf '%q ' "${build[@]}" > "${out_dir}/build-command.txt"; printf '\n' >> "${out_dir}/build-command.txt"
{ time "${build[@]}"; } > "${out_dir}/build-output.txt" 2>&1
find "${build_dir}/bin" -maxdepth 1 -type f -printf '%f %s bytes\n' | sort > "${out_dir}/build-artifacts.txt"
sha256sum "${build_dir}/bin/llama-bench" "${build_dir}/bin/llama-debug" \
    "${build_dir}/bin/test-moe-demand" "${build_dir}/bin/test-moe-scheduler" \
    "${build_dir}/bin/test-moe-static-slots" > "${out_dir}/build-artifacts-sha256.txt"
